// Persistent 64-Layer Arch 3A TP2 Verifier Daemon (Rank 0 on m6, Rank 1 on m6b).
//
// Process topology (zero Thunderbolt sockets in this compute process!):
//   - Rank 0 (m6):
//       * Listens on localhost Unix domain socket (--sock) + maps localhost POSIX SHM (--ctrl-shm)
//         for v8_server.py (Python tp2_verify.py).
//       * Talks to Rank 1 EXCLUSIVELY through local tp2_rdma_helper (--shm) over POSIX SHM:
//           - Hot 128-sync verify path: zero-copy IB Verbs UC RDMA (HELPER_OP_RDMA_EXCH)
//           - Control RPCs, GDN/KV handover, sampled logits: reliable TCP inside helper (HELPER_OP_TCP_SEND/RECV)
//   - Rank 1 (m6b):
//       * Receives commands from Rank 0 via its local tp2_rdma_helper (--shm) and executes in lockstep.
//
// Build:
//   xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
//     -o tp2_worker tp2_worker.m
//
// Usage:
//   tp2_worker --delete-cache <del_dylib> <pkg1> [pkg2 ...]
//   tp2_worker --rank <0|1> --metal <tp2_mix_v2.metal> --model <rank_dir> --shm <rdma_shm> \
//              --T <8|16> --Lmax <98304> [--sock /tmp/tp2_worker_r0.sock] [--ctrl-shm /tp2_ctrl_r0]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <arm_neon.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include "tp2_ipc.h"

_Static_assert(sizeof(Tp2Req) == 212, "Tp2Req size must match Python struct");
_Static_assert(sizeof(Tp2Resp) == 160, "Tp2Resp size must match Python struct");
_Static_assert(offsetof(Tp2CtrlShm, emb) == 0, "emb offset");
_Static_assert(offsetof(Tp2CtrlShm, taps) == 163840, "taps offset");
_Static_assert(offsetof(Tp2CtrlShm, logits) == 983040, "logits offset");
_Static_assert(offsetof(Tp2CtrlShm, xfer) == 8929280, "xfer offset");
_Static_assert(sizeof(Tp2CtrlShm) == 8929280 + 208 * 1024 * 1024, "Tp2CtrlShm size");

static const int TAP_LAYERS[TP2_NTAPS] = {5, 19, 33, 47, 61};

static mach_timebase_info_data_t g_tb;
static volatile sig_atomic_t g_sig_stop = 0;
static void on_sig(int s) { (void)s; g_sig_stop = 1; }

static double now_us(void) { return (double)mach_absolute_time() * g_tb.numer / g_tb.denom / 1e3; }
static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "tp2_worker: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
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

// ---- NEON fp16 layout, residual, tap & state conversion helpers ----------------------------------------------------
static inline void packToANE(const _Float16 *src, _Float16 *dst, int64_t sc, int T) {
    if (sc == T) { memcpy(dst, src, (size_t)TP2_HID * (size_t)T * 2u); return; }
    for (int c = 0; c < TP2_HID; c++) {
        const float16_t *s = (const float16_t *)(src + (size_t)c * T);
        float16_t *d = (float16_t *)(dst + (size_t)c * sc);
        for (int t = 0; t < T; t += 8) vst1q_f16(d + t, vld1q_f16(s + t));
    }
}

static inline void packSingleColToANE(const _Float16 *src, int col, int T_src, _Float16 *dst, int64_t sc, int T_dst) {
    for (int c = 0; c < TP2_HID; c++) {
        _Float16 *d = dst + (size_t)c * sc;
        d[0] = src[(size_t)c * T_src + col];
        for (int t = 1; t < T_dst; t++) d[t] = (_Float16)0.0f;
    }
}

static inline void add3AndPackANE(_Float16 *x, const _Float16 *r0, const _Float16 *r1,
                                  _Float16 *dst_ane, int64_t sc, int T) {
    for (int c = 0; c < TP2_HID; c++) {
        size_t o = (size_t)c * T;
        float16_t *d = (float16_t *)(dst_ane + (size_t)c * sc);
        for (int t = 0; t < T; t += 8) {
            float16x8_t v = vaddq_f16(vld1q_f16((const float16_t *)(x + o + t)),
                                      vaddq_f16(vld1q_f16((const float16_t *)(r0 + o + t)),
                                                vld1q_f16((const float16_t *)(r1 + o + t))));
            vst1q_f16((float16_t *)(x + o + t), v);
            vst1q_f16(d + t, v);
        }
    }
}

static inline void add3InPlace(_Float16 *x, const _Float16 *r0, const _Float16 *r1, int T) {
    size_t n = (size_t)TP2_HID * T;
    for (size_t i = 0; i < n; i += 8) {
        float16x8_t v = vaddq_f16(vld1q_f16((const float16_t *)(x + i)),
                                  vaddq_f16(vld1q_f16((const float16_t *)(r0 + i)),
                                            vld1q_f16((const float16_t *)(r1 + i))));
        vst1q_f16((float16_t *)(x + i), v);
    }
}

static inline void computeRmsInvDec(const _Float16 *x, float *inv, int T) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    if (T == 8) {
        for (int c = 0; c < TP2_HID; c++) {
            float16x8_t v = vld1q_f16((const float16_t *)(x + (size_t)c * 8u));
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(v)), hi = vcvt_f32_f16(vget_high_f16(v));
            s0 = vfmaq_f32(s0, lo, lo); s1 = vfmaq_f32(s1, hi, hi);
        }
    } else {
        for (int c = 0; c < TP2_HID; c++) {
            const float16_t *p = (const float16_t *)(x + (size_t)c * (size_t)T);
            float16x8_t v0 = vld1q_f16(p), v1 = vld1q_f16(p + 8);
            float32x4_t a0 = vcvt_f32_f16(vget_low_f16(v0)), a1 = vcvt_f32_f16(vget_high_f16(v0));
            float32x4_t a2 = vcvt_f32_f16(vget_low_f16(v1)), a3 = vcvt_f32_f16(vget_high_f16(v1));
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
        }
    }
    float tmp[16];
    vst1q_f32(tmp, s0); vst1q_f32(tmp + 4, s1);
    if (T == 16) { vst1q_f32(tmp + 8, s2); vst1q_f32(tmp + 12, s3); }
    for (int t = 0; t < T; t++) inv[t] = 1.0f / sqrtf(tmp[t] / (float)TP2_HID + 1e-6f);
}

static inline void computeRmsInvDec32(const _Float16 *x, float *inv) {
    float32x4_t s[8];
    for (int k = 0; k < 8; k++) s[k] = vdupq_n_f32(0.0f);
    for (int c = 0; c < TP2_HID; c++) {
        const float16_t *p = (const float16_t *)(x + (size_t)c * 32u);
        for (int q = 0; q < 4; q++) {
            float16x8_t v = vld1q_f16(p + q * 8);
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(v)), hi = vcvt_f32_f16(vget_high_f16(v));
            s[q * 2]     = vfmaq_f32(s[q * 2],     lo, lo);
            s[q * 2 + 1] = vfmaq_f32(s[q * 2 + 1], hi, hi);
        }
    }
    float tmp[32];
    for (int k = 0; k < 8; k++) vst1q_f32(tmp + k * 4, s[k]);
    for (int t = 0; t < 32; t++) inv[t] = 1.0f / sqrtf(tmp[t] / (float)TP2_HID + 1e-6f);
}

static inline void add3InPlaceInv32(_Float16 *x, const _Float16 *r0, const _Float16 *r1, float *inv) {
    float32x4_t s[8];
    for (int k = 0; k < 8; k++) s[k] = vdupq_n_f32(0.0f);
    for (int c = 0; c < TP2_HID; c++) {
        size_t o = (size_t)c * 32u;
        for (int q = 0; q < 4; q++) {
            size_t oq = o + (size_t)q * 8u;
            float16x8_t v = vaddq_f16(vld1q_f16((const float16_t *)(x + oq)),
                                      vaddq_f16(vld1q_f16((const float16_t *)(r0 + oq)),
                                                vld1q_f16((const float16_t *)(r1 + oq))));
            vst1q_f16((float16_t *)(x + oq), v);
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(v)), hi = vcvt_f32_f16(vget_high_f16(v));
            s[q * 2]     = vfmaq_f32(s[q * 2],     lo, lo);
            s[q * 2 + 1] = vfmaq_f32(s[q * 2 + 1], hi, hi);
        }
    }
    float tmp[32];
    for (int k = 0; k < 8; k++) vst1q_f32(tmp + k * 4, s[k]);
    for (int t = 0; t < 32; t++) inv[t] = 1.0f / sqrtf(tmp[t] / (float)TP2_HID + 1e-6f);
}

static inline void add3AndPackANEHalf32(_Float16 *x, const _Float16 *r0, const _Float16 *r1,
                                        _Float16 *dst_ane, int64_t sc) {
    for (int c = 0; c < TP2_HID; c++) {
        size_t o = (size_t)c * 32u;
        float16_t *d = (float16_t *)(dst_ane + (size_t)c * (size_t)sc);
        float16x8_t v0 = vaddq_f16(vld1q_f16((const float16_t *)(x + o)),
                                   vaddq_f16(vld1q_f16((const float16_t *)(r0 + o)),
                                             vld1q_f16((const float16_t *)(r1 + o))));
        float16x8_t v1 = vaddq_f16(vld1q_f16((const float16_t *)(x + o + 8)),
                                   vaddq_f16(vld1q_f16((const float16_t *)(r0 + o + 8)),
                                             vld1q_f16((const float16_t *)(r1 + o + 8))));
        float16x8_t v2 = vaddq_f16(vld1q_f16((const float16_t *)(x + o + 16)),
                                   vaddq_f16(vld1q_f16((const float16_t *)(r0 + o + 16)),
                                             vld1q_f16((const float16_t *)(r1 + o + 16))));
        float16x8_t v3 = vaddq_f16(vld1q_f16((const float16_t *)(x + o + 24)),
                                   vaddq_f16(vld1q_f16((const float16_t *)(r0 + o + 24)),
                                             vld1q_f16((const float16_t *)(r1 + o + 24))));
        vst1q_f16((float16_t *)(x + o),      v0);
        vst1q_f16((float16_t *)(x + o + 8),  v1);
        vst1q_f16((float16_t *)(x + o + 16), v2);
        vst1q_f16((float16_t *)(x + o + 24), v3);
        vst1q_f16(d,     v0);
        vst1q_f16(d + 8, v1);
    }
}

static inline void add3InPlaceInv32Q8Range(_Float16 *x, const uint8_t *a_buf, const uint8_t *b_buf,
                                           int blk0, int blk1, float out_ss[32]) {
    const float16_t *sa_all = (const float16_t *)a_buf;
    const int8_t    *qa_all = (const int8_t *)(a_buf + 10240u);
    const float16_t *sb_all = (const float16_t *)b_buf;
    const int8_t    *qb_all = (const int8_t *)(b_buf + 10240u);
    float32x4_t sa_acc[8], sb_acc[8];
    for (int k = 0; k < 8; k++) { sa_acc[k] = vdupq_n_f32(0.0f); sb_acc[k] = vdupq_n_f32(0.0f); }
    for (int blk = blk0; blk < blk1; blk++) {
        size_t bo = (size_t)blk * 32u;
        float16x8_t sa0 = vld1q_f16(sa_all + bo),      sa1 = vld1q_f16(sa_all + bo + 8);
        float16x8_t sa2 = vld1q_f16(sa_all + bo + 16), sa3 = vld1q_f16(sa_all + bo + 24);
        float16x8_t sb0 = vld1q_f16(sb_all + bo),      sb1 = vld1q_f16(sb_all + bo + 8);
        float16x8_t sb2 = vld1q_f16(sb_all + bo + 16), sb3 = vld1q_f16(sb_all + bo + 24);
        int c0 = blk * 32;
        for (int r = 0; r < 32; r += 2) {
            size_t o = (size_t)(c0 + r) * 32u;
            size_t o2 = o + 32u;
            int8x16_t qa01 = vld1q_s8(qa_all + o),       qa23 = vld1q_s8(qa_all + o + 16);
            int8x16_t qb01 = vld1q_s8(qb_all + o),       qb23 = vld1q_s8(qb_all + o + 16);
            int8x16_t qa45 = vld1q_s8(qa_all + o2),      qa67 = vld1q_s8(qa_all + o2 + 16);
            int8x16_t qb45 = vld1q_s8(qb_all + o2),      qb67 = vld1q_s8(qb_all + o2 + 16);
            float16x8_t v0 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa01))),  sa0),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb01))),  sb0);
            float16x8_t v1 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 8)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa01))), sa1),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb01))), sb1);
            float16x8_t v2 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 16)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa23))),  sa2),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb23))),  sb2);
            float16x8_t v3 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 24)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa23))), sa3),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb23))), sb3);
            float16x8_t w0 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa45))),  sa0),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb45))),  sb0);
            float16x8_t w1 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2 + 8)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa45))), sa1),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb45))), sb1);
            float16x8_t w2 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2 + 16)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa67))),  sa2),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb67))),  sb2);
            float16x8_t w3 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2 + 24)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa67))), sa3),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb67))), sb3);
            vst1q_f16((float16_t *)(x + o),       v0); vst1q_f16((float16_t *)(x + o + 8),   v1);
            vst1q_f16((float16_t *)(x + o + 16),  v2); vst1q_f16((float16_t *)(x + o + 24),  v3);
            vst1q_f16((float16_t *)(x + o2),      w0); vst1q_f16((float16_t *)(x + o2 + 8),  w1);
            vst1q_f16((float16_t *)(x + o2 + 16), w2); vst1q_f16((float16_t *)(x + o2 + 24), w3);
            float32x4_t a0 = vcvt_f32_f16(vget_low_f16(v0)), a1 = vcvt_f32_f16(vget_high_f16(v0));
            float32x4_t a2 = vcvt_f32_f16(vget_low_f16(v1)), a3 = vcvt_f32_f16(vget_high_f16(v1));
            float32x4_t a4 = vcvt_f32_f16(vget_low_f16(v2)), a5 = vcvt_f32_f16(vget_high_f16(v2));
            float32x4_t a6 = vcvt_f32_f16(vget_low_f16(v3)), a7 = vcvt_f32_f16(vget_high_f16(v3));
            float32x4_t b0 = vcvt_f32_f16(vget_low_f16(w0)), b1 = vcvt_f32_f16(vget_high_f16(w0));
            float32x4_t b2 = vcvt_f32_f16(vget_low_f16(w1)), b3 = vcvt_f32_f16(vget_high_f16(w1));
            float32x4_t b4 = vcvt_f32_f16(vget_low_f16(w2)), b5 = vcvt_f32_f16(vget_high_f16(w2));
            float32x4_t b6 = vcvt_f32_f16(vget_low_f16(w3)), b7 = vcvt_f32_f16(vget_high_f16(w3));
            sa_acc[0] = vfmaq_f32(sa_acc[0], a0, a0); sb_acc[0] = vfmaq_f32(sb_acc[0], b0, b0);
            sa_acc[1] = vfmaq_f32(sa_acc[1], a1, a1); sb_acc[1] = vfmaq_f32(sb_acc[1], b1, b1);
            sa_acc[2] = vfmaq_f32(sa_acc[2], a2, a2); sb_acc[2] = vfmaq_f32(sb_acc[2], b2, b2);
            sa_acc[3] = vfmaq_f32(sa_acc[3], a3, a3); sb_acc[3] = vfmaq_f32(sb_acc[3], b3, b3);
            sa_acc[4] = vfmaq_f32(sa_acc[4], a4, a4); sb_acc[4] = vfmaq_f32(sb_acc[4], b4, b4);
            sa_acc[5] = vfmaq_f32(sa_acc[5], a5, a5); sb_acc[5] = vfmaq_f32(sb_acc[5], b5, b5);
            sa_acc[6] = vfmaq_f32(sa_acc[6], a6, a6); sb_acc[6] = vfmaq_f32(sb_acc[6], b6, b6);
            sa_acc[7] = vfmaq_f32(sa_acc[7], a7, a7); sb_acc[7] = vfmaq_f32(sb_acc[7], b7, b7);
        }
    }
    for (int k = 0; k < 8; k++) vst1q_f32(out_ss + k * 4, vaddq_f32(sa_acc[k], sb_acc[k]));
}

static inline void add3InPlaceInv32Q6Range(_Float16 *x, const uint8_t *a_buf, const uint8_t *b_buf,
                                           int blk0, int blk1, float out_ss[32]) {
    const float16_t *sa_all = (const float16_t *)a_buf;
    const uint8_t   *la_all = a_buf + 10240u;
    const uint8_t   *ha_all = a_buf + 92160u;
    const float16_t *sb_all = (const float16_t *)b_buf;
    const uint8_t   *lb_all = b_buf + 10240u;
    const uint8_t   *hb_all = b_buf + 92160u;
    const uint8x16_t m0f = vdupq_n_u8(0x0F), m03 = vdupq_n_u8(0x03), m0c = vdupq_n_u8(0x0C), m30 = vdupq_n_u8(0x30), mc0 = vdupq_n_u8(0xC0);
    const int8x16_t  b32 = vdupq_n_s8(32);
    float32x4_t sa_acc[8], sb_acc[8];
    for (int k = 0; k < 8; k++) { sa_acc[k] = vdupq_n_f32(0.0f); sb_acc[k] = vdupq_n_f32(0.0f); }
    for (int blk = blk0; blk < blk1; blk++) {
        size_t bo = (size_t)blk * 32u;
        float16x8_t sa0 = vld1q_f16(sa_all + bo),      sa1 = vld1q_f16(sa_all + bo + 8);
        float16x8_t sa2 = vld1q_f16(sa_all + bo + 16), sa3 = vld1q_f16(sa_all + bo + 24);
        float16x8_t sb0 = vld1q_f16(sb_all + bo),      sb1 = vld1q_f16(sb_all + bo + 8);
        float16x8_t sb2 = vld1q_f16(sb_all + bo + 16), sb3 = vld1q_f16(sb_all + bo + 24);
        int c0 = blk * 32;
        for (int q = 0; q < 8; q++) {
            size_t lo0 = (size_t)(blk * 16 + q * 2) * 32u;
            size_t lo1 = lo0 + 32u;
            size_t ho  = (size_t)(blk * 8 + q) * 32u;
            uint8x16_t a_l0_0 = vld1q_u8(la_all + lo0),      a_l0_1 = vld1q_u8(la_all + lo0 + 16);
            uint8x16_t a_l1_0 = vld1q_u8(la_all + lo1),      a_l1_1 = vld1q_u8(la_all + lo1 + 16);
            uint8x16_t a_h_0  = vld1q_u8(ha_all + ho),       a_h_1  = vld1q_u8(ha_all + ho + 16);
            uint8x16_t b_l0_0 = vld1q_u8(lb_all + lo0),      b_l0_1 = vld1q_u8(lb_all + lo0 + 16);
            uint8x16_t b_l1_0 = vld1q_u8(lb_all + lo1),      b_l1_1 = vld1q_u8(lb_all + lo1 + 16);
            uint8x16_t b_h_0  = vld1q_u8(hb_all + ho),       b_h_1  = vld1q_u8(hb_all + ho + 16);

            int8x16_t qa_0[4], qa_1[4], qb_0[4], qb_1[4];
            qa_0[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l0_0, m0f), vshlq_n_u8(vandq_u8(a_h_0, m03), 4))), b32);
            qa_1[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l0_1, m0f), vshlq_n_u8(vandq_u8(a_h_1, m03), 4))), b32);
            qb_0[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l0_0, m0f), vshlq_n_u8(vandq_u8(b_h_0, m03), 4))), b32);
            qb_1[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l0_1, m0f), vshlq_n_u8(vandq_u8(b_h_1, m03), 4))), b32);

            qa_0[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l0_0, 4), vshlq_n_u8(vandq_u8(a_h_0, m0c), 2))), b32);
            qa_1[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l0_1, 4), vshlq_n_u8(vandq_u8(a_h_1, m0c), 2))), b32);
            qb_0[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l0_0, 4), vshlq_n_u8(vandq_u8(b_h_0, m0c), 2))), b32);
            qb_1[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l0_1, 4), vshlq_n_u8(vandq_u8(b_h_1, m0c), 2))), b32);

            qa_0[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l1_0, m0f), vandq_u8(a_h_0, m30))), b32);
            qa_1[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l1_1, m0f), vandq_u8(a_h_1, m30))), b32);
            qb_0[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l1_0, m0f), vandq_u8(b_h_0, m30))), b32);
            qb_1[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l1_1, m0f), vandq_u8(b_h_1, m30))), b32);

            qa_0[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l1_0, 4), vshrq_n_u8(vandq_u8(a_h_0, mc0), 2))), b32);
            qa_1[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l1_1, 4), vshrq_n_u8(vandq_u8(a_h_1, mc0), 2))), b32);
            qb_0[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l1_0, 4), vshrq_n_u8(vandq_u8(b_h_0, mc0), 2))), b32);
            qb_1[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l1_1, 4), vshrq_n_u8(vandq_u8(b_h_1, mc0), 2))), b32);

            for (int rr = 0; rr < 4; rr += 2) {
                size_t o  = (size_t)(c0 + q * 4 + rr) * 32u;
                size_t o2 = o + 32u;
                float16x8_t v0 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o)),      vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa_0[rr]))),    sa0), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb_0[rr]))),    sb0);
                float16x8_t v1 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 8)),  vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa_0[rr]))),   sa1), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb_0[rr]))),   sb1);
                float16x8_t v2 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 16)), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa_1[rr]))),    sa2), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb_1[rr]))),    sb2);
                float16x8_t v3 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 24)), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa_1[rr]))),   sa3), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb_1[rr]))),   sb3);
                float16x8_t w0 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2)),     vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa_0[rr+1]))),  sa0), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb_0[rr+1]))),  sb0);
                float16x8_t w1 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2 + 8)), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa_0[rr+1]))), sa1), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb_0[rr+1]))), sb1);
                float16x8_t w2 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2 + 16)),vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa_1[rr+1]))),  sa2), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb_1[rr+1]))),  sb2);
                float16x8_t w3 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2 + 24)),vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa_1[rr+1]))), sa3), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb_1[rr+1]))), sb3);
                vst1q_f16((float16_t *)(x + o),       v0); vst1q_f16((float16_t *)(x + o + 8),   v1);
                vst1q_f16((float16_t *)(x + o + 16),  v2); vst1q_f16((float16_t *)(x + o + 24),  v3);
                vst1q_f16((float16_t *)(x + o2),      w0); vst1q_f16((float16_t *)(x + o2 + 8),  w1);
                vst1q_f16((float16_t *)(x + o2 + 16), w2); vst1q_f16((float16_t *)(x + o2 + 24), w3);
                float32x4_t a0 = vcvt_f32_f16(vget_low_f16(v0)), a1 = vcvt_f32_f16(vget_high_f16(v0));
                float32x4_t a2 = vcvt_f32_f16(vget_low_f16(v1)), a3 = vcvt_f32_f16(vget_high_f16(v1));
                float32x4_t a4 = vcvt_f32_f16(vget_low_f16(v2)), a5 = vcvt_f32_f16(vget_high_f16(v2));
                float32x4_t a6 = vcvt_f32_f16(vget_low_f16(v3)), a7 = vcvt_f32_f16(vget_high_f16(v3));
                float32x4_t b0 = vcvt_f32_f16(vget_low_f16(w0)), b1 = vcvt_f32_f16(vget_high_f16(w0));
                float32x4_t b2 = vcvt_f32_f16(vget_low_f16(w1)), b3 = vcvt_f32_f16(vget_high_f16(w1));
                float32x4_t b4 = vcvt_f32_f16(vget_low_f16(w2)), b5 = vcvt_f32_f16(vget_high_f16(w2));
                float32x4_t b6 = vcvt_f32_f16(vget_low_f16(w3)), b7 = vcvt_f32_f16(vget_high_f16(w3));
                sa_acc[0] = vfmaq_f32(sa_acc[0], a0, a0); sb_acc[0] = vfmaq_f32(sb_acc[0], b0, b0);
                sa_acc[1] = vfmaq_f32(sa_acc[1], a1, a1); sb_acc[1] = vfmaq_f32(sb_acc[1], b1, b1);
                sa_acc[2] = vfmaq_f32(sa_acc[2], a2, a2); sb_acc[2] = vfmaq_f32(sb_acc[2], b2, b2);
                sa_acc[3] = vfmaq_f32(sa_acc[3], a3, a3); sb_acc[3] = vfmaq_f32(sb_acc[3], b3, b3);
                sa_acc[4] = vfmaq_f32(sa_acc[4], a4, a4); sb_acc[4] = vfmaq_f32(sb_acc[4], b4, b4);
                sa_acc[5] = vfmaq_f32(sa_acc[5], a5, a5); sb_acc[5] = vfmaq_f32(sb_acc[5], b5, b5);
                sa_acc[6] = vfmaq_f32(sa_acc[6], a6, a6); sb_acc[6] = vfmaq_f32(sb_acc[6], b6, b6);
                sa_acc[7] = vfmaq_f32(sa_acc[7], a7, a7); sb_acc[7] = vfmaq_f32(sb_acc[7], b7, b7);
            }
        }
    }
    for (int k = 0; k < 8; k++) vst1q_f32(out_ss + k * 4, vaddq_f32(sa_acc[k], sb_acc[k]));
}

static inline void add3InPlaceInv32Q4Range(_Float16 *x, const uint8_t *a_buf, const uint8_t *b_buf,
                                           int blk0, int blk1, float out_ss[32]) {
    const float16_t *sa_all = (const float16_t *)a_buf;
    const uint8_t   *la_all = a_buf + 10240u;
    const float16_t *sb_all = (const float16_t *)b_buf;
    const uint8_t   *lb_all = b_buf + 10240u;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  b8  = vdupq_n_s8(8);
    float32x4_t sa_acc[8], sb_acc[8];
    for (int k = 0; k < 8; k++) { sa_acc[k] = vdupq_n_f32(0.0f); sb_acc[k] = vdupq_n_f32(0.0f); }
    for (int blk = blk0; blk < blk1; blk++) {
        size_t bo = (size_t)blk * 32u;
        float16x8_t sa0 = vld1q_f16(sa_all + bo),      sa1 = vld1q_f16(sa_all + bo + 8);
        float16x8_t sa2 = vld1q_f16(sa_all + bo + 16), sa3 = vld1q_f16(sa_all + bo + 24);
        float16x8_t sb0 = vld1q_f16(sb_all + bo),      sb1 = vld1q_f16(sb_all + bo + 8);
        float16x8_t sb2 = vld1q_f16(sb_all + bo + 16), sb3 = vld1q_f16(sb_all + bo + 24);
        int c0 = blk * 32;
        for (int p = 0; p < 16; p++) {
            size_t lo = (size_t)(blk * 16 + p) * 32u;
            uint8x16_t al0 = vld1q_u8(la_all + lo), al1 = vld1q_u8(la_all + lo + 16);
            uint8x16_t bl0 = vld1q_u8(lb_all + lo), bl1 = vld1q_u8(lb_all + lo + 16);
            int8x16_t qa01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(al0, m0f)), b8);
            int8x16_t qa23 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(al1, m0f)), b8);
            int8x16_t qb01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bl0, m0f)), b8);
            int8x16_t qb23 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bl1, m0f)), b8);
            int8x16_t qa45 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(al0, 4)), b8);
            int8x16_t qa67 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(al1, 4)), b8);
            int8x16_t qb45 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bl0, 4)), b8);
            int8x16_t qb67 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bl1, 4)), b8);
            size_t o = (size_t)(c0 + p * 2) * 32u, o2 = o + 32u;
            float16x8_t v0 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o)),      vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa01))),  sa0), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb01))),  sb0);
            float16x8_t v1 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 8)),  vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa01))), sa1), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb01))), sb1);
            float16x8_t v2 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 16)), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa23))),  sa2), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb23))),  sb2);
            float16x8_t v3 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 24)), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa23))), sa3), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb23))), sb3);
            float16x8_t w0 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2)),     vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa45))),  sa0), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb45))),  sb0);
            float16x8_t w1 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2 + 8)), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa45))), sa1), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb45))), sb1);
            float16x8_t w2 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2 + 16)),vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa67))),  sa2), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb67))),  sb2);
            float16x8_t w3 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o2 + 24)),vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa67))), sa3), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb67))), sb3);
            vst1q_f16((float16_t *)(x + o),       v0); vst1q_f16((float16_t *)(x + o + 8),   v1);
            vst1q_f16((float16_t *)(x + o + 16),  v2); vst1q_f16((float16_t *)(x + o + 24),  v3);
            vst1q_f16((float16_t *)(x + o2),      w0); vst1q_f16((float16_t *)(x + o2 + 8),  w1);
            vst1q_f16((float16_t *)(x + o2 + 16), w2); vst1q_f16((float16_t *)(x + o2 + 24), w3);
            float32x4_t a0 = vcvt_f32_f16(vget_low_f16(v0)), a1 = vcvt_f32_f16(vget_high_f16(v0));
            float32x4_t a2 = vcvt_f32_f16(vget_low_f16(v1)), a3 = vcvt_f32_f16(vget_high_f16(v1));
            float32x4_t a4 = vcvt_f32_f16(vget_low_f16(v2)), a5 = vcvt_f32_f16(vget_high_f16(v2));
            float32x4_t a6 = vcvt_f32_f16(vget_low_f16(v3)), a7 = vcvt_f32_f16(vget_high_f16(v3));
            float32x4_t b0 = vcvt_f32_f16(vget_low_f16(w0)), b1 = vcvt_f32_f16(vget_high_f16(w0));
            float32x4_t b2 = vcvt_f32_f16(vget_low_f16(w1)), b3 = vcvt_f32_f16(vget_high_f16(w1));
            float32x4_t b4 = vcvt_f32_f16(vget_low_f16(w2)), b5 = vcvt_f32_f16(vget_high_f16(w2));
            float32x4_t b6 = vcvt_f32_f16(vget_low_f16(w3)), b7 = vcvt_f32_f16(vget_high_f16(w3));
            sa_acc[0] = vfmaq_f32(sa_acc[0], a0, a0); sb_acc[0] = vfmaq_f32(sb_acc[0], b0, b0);
            sa_acc[1] = vfmaq_f32(sa_acc[1], a1, a1); sb_acc[1] = vfmaq_f32(sb_acc[1], b1, b1);
            sa_acc[2] = vfmaq_f32(sa_acc[2], a2, a2); sb_acc[2] = vfmaq_f32(sb_acc[2], b2, b2);
            sa_acc[3] = vfmaq_f32(sa_acc[3], a3, a3); sb_acc[3] = vfmaq_f32(sb_acc[3], b3, b3);
            sa_acc[4] = vfmaq_f32(sa_acc[4], a4, a4); sb_acc[4] = vfmaq_f32(sb_acc[4], b4, b4);
            sa_acc[5] = vfmaq_f32(sa_acc[5], a5, a5); sb_acc[5] = vfmaq_f32(sb_acc[5], b5, b5);
            sa_acc[6] = vfmaq_f32(sa_acc[6], a6, a6); sb_acc[6] = vfmaq_f32(sb_acc[6], b6, b6);
            sa_acc[7] = vfmaq_f32(sa_acc[7], a7, a7); sb_acc[7] = vfmaq_f32(sb_acc[7], b7, b7);
        }
    }
    for (int k = 0; k < 8; k++) vst1q_f32(out_ss + k * 4, vaddq_f32(sa_acc[k], sb_acc[k]));
}

// Persistent low-latency multi-thread pool for add3InPlaceInv32Q8/Q6/Q4 with RDMA-hidden pre-wake!
static int g_rdma_q8 = 2;    // TP2_RDMA_Q8: 0=FP16 (320KB), 1=Q8 (170KB), 2=Q6 (130KB, default), 3=Q4 (90KB)
static int g_q8_threads = 2; // TP2_Q8_THREADS (1..4, default 2)
static inline void add3InPlaceInv32QRange(_Float16 *x, const uint8_t *a_buf, const uint8_t *b_buf,
                                          int blk0, int blk1, float out_ss[32]) {
    if (g_rdma_q8 == 3) add3InPlaceInv32Q4Range(x, a_buf, b_buf, blk0, blk1, out_ss);
    else if (g_rdma_q8 == 2) add3InPlaceInv32Q6Range(x, a_buf, b_buf, blk0, blk1, out_ss);
    else add3InPlaceInv32Q8Range(x, a_buf, b_buf, blk0, blk1, out_ss);
}
typedef struct {
    pthread_t thr;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    _Atomic uint64_t prod_seq;
    _Atomic uint64_t done_seq;
    _Atomic uint64_t wake_seq;
    _Atomic int sleeping;
    _Atomic int stop;
    int blk0, blk1;
    _Float16 *x;
    const uint8_t *a_buf;
    const uint8_t *b_buf;
    float ss[32] __attribute__((aligned(64)));
} Q8CpuWorker;

typedef struct {
    int started;
    int n_threads;
    int n_helpers;
    Q8CpuWorker w[3] __attribute__((aligned(64)));
} Q8CpuPool;
static Q8CpuPool g_q8p;

static void *q8CpuWorkerLoop(void *arg) {
    Q8CpuWorker *w = (Q8CpuWorker *)arg;
    uint64_t cons = 0, wcons = 0;
    for (;;) {
        uint64_t prod = atomic_load_explicit(&w->prod_seq, memory_order_acquire);
        if (prod == cons) {
            // Sleep immediately during GPU compute (0 W!); q8CpuPreWake() wakes us 55 us before work arrives!
            pthread_mutex_lock(&w->mu);
            atomic_store_explicit(&w->sleeping, 1, memory_order_seq_cst);
            while ((prod = atomic_load_explicit(&w->prod_seq, memory_order_seq_cst)) == cons &&
                   atomic_load_explicit(&w->wake_seq, memory_order_seq_cst) == wcons &&
                   !atomic_load_explicit(&w->stop, memory_order_acquire)) {
                pthread_cond_wait(&w->cv, &w->mu);
            }
            atomic_store_explicit(&w->sleeping, 0, memory_order_relaxed);
            wcons = atomic_load_explicit(&w->wake_seq, memory_order_relaxed);
            pthread_mutex_unlock(&w->mu);
            // If pre-woken during RDMA flight, spin up to 250 us for prod_seq to arrive
            if (prod == cons && !atomic_load_explicit(&w->stop, memory_order_acquire)) {
                double t0 = now_us();
                while ((prod = atomic_load_explicit(&w->prod_seq, memory_order_acquire)) == cons &&
                       !atomic_load_explicit(&w->stop, memory_order_acquire)) {
                    for (int k = 0; k < 64; k++) {
                        prod = atomic_load_explicit(&w->prod_seq, memory_order_acquire);
                        if (prod != cons) break;
                        __asm__ volatile("yield");
                    }
                    if (prod != cons || now_us() - t0 > 250.0) break;
                }
            }
        }
        if (prod == cons) {
            if (atomic_load_explicit(&w->stop, memory_order_acquire)) break;
            continue;
        }
        add3InPlaceInv32QRange(w->x, w->a_buf, w->b_buf, w->blk0, w->blk1, w->ss);
        cons = prod;
        atomic_store_explicit(&w->done_seq, cons, memory_order_release);
    }
    return NULL;
}

static void q8CpuPoolStart(void) {
    if (g_q8p.started) return;
    memset(&g_q8p, 0, sizeof g_q8p);
    int nt = g_q8_threads;
    if (nt < 1) nt = 1;
    if (nt > 4) nt = 4;
    g_q8p.n_threads = nt;
    g_q8p.n_helpers = nt - 1;
    int chunk = 160 / nt;
    for (int h = 0; h < g_q8p.n_helpers; h++) {
        Q8CpuWorker *w = &g_q8p.w[h];
        w->blk0 = (h + 1) * chunk;
        w->blk1 = (h + 1 == g_q8p.n_helpers) ? 160 : (h + 2) * chunk;
        pthread_mutex_init(&w->mu, NULL);
        pthread_cond_init(&w->cv, NULL);
        pthread_create(&w->thr, NULL, q8CpuWorkerLoop, w);
    }
    g_q8p.started = 1;
}

// Call right after shmStartExchange32Q8: overlaps ~12 us thread wakeup behind the ~55 us RDMA transfer!
static inline void q8CpuPreWake(void) {
    if (!g_q8p.started) q8CpuPoolStart();
    int nh = g_q8p.n_helpers;
    for (int h = 0; h < nh; h++) {
        Q8CpuWorker *w = &g_q8p.w[h];
        uint64_t wn = atomic_load_explicit(&w->wake_seq, memory_order_relaxed) + 1u;
        atomic_store_explicit(&w->wake_seq, wn, memory_order_seq_cst);
        if (atomic_load_explicit(&w->sleeping, memory_order_seq_cst)) {
            pthread_mutex_lock(&w->mu);
            pthread_cond_signal(&w->cv);
            pthread_mutex_unlock(&w->mu);
        }
    }
}

static inline void add3InPlaceInv32Q8(_Float16 *x, const uint8_t *a_buf, const uint8_t *b_buf, float *inv) {
    if (!g_q8p.started) q8CpuPoolStart();
    if (g_q8p.n_helpers == 0) {
        float ss0[32];
        add3InPlaceInv32QRange(x, a_buf, b_buf, 0, 160, ss0);
        for (int t = 0; t < 32; t++) inv[t] = 1.0f / sqrtf(ss0[t] / (float)TP2_HID + 1e-6f);
        return;
    }
    int nh = g_q8p.n_helpers;
    uint64_t next = atomic_load_explicit(&g_q8p.w[0].prod_seq, memory_order_relaxed) + 1u;
    for (int h = 0; h < nh; h++) {
        Q8CpuWorker *w = &g_q8p.w[h];
        w->x = x; w->a_buf = a_buf; w->b_buf = b_buf;
        atomic_store_explicit(&w->prod_seq, next, memory_order_seq_cst);
        if (atomic_load_explicit(&w->sleeping, memory_order_seq_cst)) {
            pthread_mutex_lock(&w->mu);
            pthread_cond_signal(&w->cv);
            pthread_mutex_unlock(&w->mu);
        }
    }
    float ss0[32];
    add3InPlaceInv32QRange(x, a_buf, b_buf, 0, g_q8p.w[0].blk0, ss0);
    for (int h = 0; h < nh; h++) {
        while (atomic_load_explicit(&g_q8p.w[h].done_seq, memory_order_acquire) < next) {}
    }
    for (int t = 0; t < 32; t++) {
        float s = ss0[t];
        for (int h = 0; h < nh; h++) s += g_q8p.w[h].ss[t];
        inv[t] = 1.0f / sqrtf(s / (float)TP2_HID + 1e-6f);
    }
}

static inline void add3AndPackANEHalf32Q8(_Float16 *x, const uint8_t *a_buf, const uint8_t *b_buf,
                                          _Float16 *dst_ane, int64_t sc) {
    if (g_rdma_q8 == 2 || g_rdma_q8 == 3) {
        float dummy_ss[32];
        add3InPlaceInv32QRange(x, a_buf, b_buf, 0, 160, dummy_ss);
        for (int c = 0; c < TP2_HID; c++) {
            size_t o = (size_t)c * 32u;
            float16_t *d = (float16_t *)(dst_ane + (size_t)c * (size_t)sc);
            vst1q_f16(d,     vld1q_f16((const float16_t *)(x + o)));
            vst1q_f16(d + 8, vld1q_f16((const float16_t *)(x + o + 8)));
        }
        return;
    }
    const float16_t *sa_all = (const float16_t *)a_buf;
    const int8_t    *qa_all = (const int8_t *)(a_buf + 10240u);
    const float16_t *sb_all = (const float16_t *)b_buf;
    const int8_t    *qb_all = (const int8_t *)(b_buf + 10240u);
    for (int blk = 0; blk < 160; blk++) {
        size_t bo = (size_t)blk * 32u;
        float16x8_t sa0 = vld1q_f16(sa_all + bo),      sa1 = vld1q_f16(sa_all + bo + 8);
        float16x8_t sa2 = vld1q_f16(sa_all + bo + 16), sa3 = vld1q_f16(sa_all + bo + 24);
        float16x8_t sb0 = vld1q_f16(sb_all + bo),      sb1 = vld1q_f16(sb_all + bo + 8);
        float16x8_t sb2 = vld1q_f16(sb_all + bo + 16), sb3 = vld1q_f16(sb_all + bo + 24);
        int c0 = blk * 32;
        for (int r = 0; r < 32; r++) {
            int c = c0 + r;
            size_t o = (size_t)c * 32u;
            float16_t *d = (float16_t *)(dst_ane + (size_t)c * (size_t)sc);
            int8x16_t qa01 = vld1q_s8(qa_all + o),      qa23 = vld1q_s8(qa_all + o + 16);
            int8x16_t qb01 = vld1q_s8(qb_all + o),      qb23 = vld1q_s8(qb_all + o + 16);
            float16x8_t v0 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa01))),  sa0),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb01))),  sb0);
            float16x8_t v1 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 8)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa01))), sa1),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb01))), sb1);
            float16x8_t v2 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 16)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa23))),  sa2),
                                                 vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb23))),  sb2);
            float16x8_t v3 = vfmaq_f16(vfmaq_f16(vld1q_f16((const float16_t *)(x + o + 24)),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa23))), sa3),
                                                 vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb23))), sb3);
            vst1q_f16((float16_t *)(x + o),      v0);
            vst1q_f16((float16_t *)(x + o + 8),  v1);
            vst1q_f16((float16_t *)(x + o + 16), v2);
            vst1q_f16((float16_t *)(x + o + 24), v3);
            vst1q_f16(d,     v0);
            vst1q_f16(d + 8, v1);
        }
    }
}

static inline void add2Q6ToF16_32(const uint8_t *a_buf, const uint8_t *b_buf, _Float16 *dst) {
    const float16_t *sa_all = (const float16_t *)a_buf;
    const uint8_t   *la_all = a_buf + 10240u;
    const uint8_t   *ha_all = a_buf + 92160u;
    const float16_t *sb_all = (const float16_t *)b_buf;
    const uint8_t   *lb_all = b_buf + 10240u;
    const uint8_t   *hb_all = b_buf + 92160u;
    const uint8x16_t m0f = vdupq_n_u8(0x0F), m03 = vdupq_n_u8(0x03), m0c = vdupq_n_u8(0x0C), m30 = vdupq_n_u8(0x30), mc0 = vdupq_n_u8(0xC0);
    const int8x16_t  b32 = vdupq_n_s8(32);
    for (int blk = 0; blk < 160; blk++) {
        size_t bo = (size_t)blk * 32u;
        float16x8_t sa0 = vld1q_f16(sa_all + bo),      sa1 = vld1q_f16(sa_all + bo + 8);
        float16x8_t sa2 = vld1q_f16(sa_all + bo + 16), sa3 = vld1q_f16(sa_all + bo + 24);
        float16x8_t sb0 = vld1q_f16(sb_all + bo),      sb1 = vld1q_f16(sb_all + bo + 8);
        float16x8_t sb2 = vld1q_f16(sb_all + bo + 16), sb3 = vld1q_f16(sb_all + bo + 24);
        int c0 = blk * 32;
        for (int q = 0; q < 8; q++) {
            size_t lo0 = (size_t)(blk * 16 + q * 2) * 32u, lo1 = lo0 + 32u;
            size_t ho  = (size_t)(blk * 8 + q) * 32u;
            uint8x16_t a_l0_0 = vld1q_u8(la_all + lo0), a_l0_1 = vld1q_u8(la_all + lo0 + 16);
            uint8x16_t a_l1_0 = vld1q_u8(la_all + lo1), a_l1_1 = vld1q_u8(la_all + lo1 + 16);
            uint8x16_t a_h_0  = vld1q_u8(ha_all + ho),  a_h_1  = vld1q_u8(ha_all + ho + 16);
            uint8x16_t b_l0_0 = vld1q_u8(lb_all + lo0), b_l0_1 = vld1q_u8(lb_all + lo0 + 16);
            uint8x16_t b_l1_0 = vld1q_u8(lb_all + lo1), b_l1_1 = vld1q_u8(lb_all + lo1 + 16);
            uint8x16_t b_h_0  = vld1q_u8(hb_all + ho),  b_h_1  = vld1q_u8(hb_all + ho + 16);
            int8x16_t qa_0[4], qa_1[4], qb_0[4], qb_1[4];
            qa_0[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l0_0, m0f), vshlq_n_u8(vandq_u8(a_h_0, m03), 4))), b32);
            qa_1[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l0_1, m0f), vshlq_n_u8(vandq_u8(a_h_1, m03), 4))), b32);
            qb_0[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l0_0, m0f), vshlq_n_u8(vandq_u8(b_h_0, m03), 4))), b32);
            qb_1[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l0_1, m0f), vshlq_n_u8(vandq_u8(b_h_1, m03), 4))), b32);
            qa_0[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l0_0, 4), vshlq_n_u8(vandq_u8(a_h_0, m0c), 2))), b32);
            qa_1[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l0_1, 4), vshlq_n_u8(vandq_u8(a_h_1, m0c), 2))), b32);
            qb_0[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l0_0, 4), vshlq_n_u8(vandq_u8(b_h_0, m0c), 2))), b32);
            qb_1[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l0_1, 4), vshlq_n_u8(vandq_u8(b_h_1, m0c), 2))), b32);
            qa_0[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l1_0, m0f), vandq_u8(a_h_0, m30))), b32);
            qa_1[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l1_1, m0f), vandq_u8(a_h_1, m30))), b32);
            qb_0[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l1_0, m0f), vandq_u8(b_h_0, m30))), b32);
            qb_1[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l1_1, m0f), vandq_u8(b_h_1, m30))), b32);
            qa_0[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l1_0, 4), vshrq_n_u8(vandq_u8(a_h_0, mc0), 2))), b32);
            qa_1[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l1_1, 4), vshrq_n_u8(vandq_u8(a_h_1, mc0), 2))), b32);
            qb_0[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l1_0, 4), vshrq_n_u8(vandq_u8(b_h_0, mc0), 2))), b32);
            qb_1[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l1_1, 4), vshrq_n_u8(vandq_u8(b_h_1, mc0), 2))), b32);
            for (int rr = 0; rr < 4; rr++) {
                size_t o = (size_t)(c0 + q * 4 + rr) * 32u;
                vst1q_f16((float16_t *)(dst + o),      vfmaq_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa_0[rr]))),  sa0), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb_0[rr]))),  sb0));
                vst1q_f16((float16_t *)(dst + o + 8),  vfmaq_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa_0[rr]))), sa1), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb_0[rr]))), sb1));
                vst1q_f16((float16_t *)(dst + o + 16), vfmaq_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa_1[rr]))),  sa2), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb_1[rr]))),  sb2));
                vst1q_f16((float16_t *)(dst + o + 24), vfmaq_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa_1[rr]))), sa3), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb_1[rr]))), sb3));
            }
        }
    }
}

static inline void add2Q8ToF16_32(const uint8_t *a_buf, const uint8_t *b_buf, _Float16 *dst) {
    if (g_rdma_q8 == 2) { add2Q6ToF16_32(a_buf, b_buf, dst); return; }
    if (g_rdma_q8 == 3) {
        memset(dst, 0, (size_t)TP2_HID * 32u * sizeof(_Float16));
        float dummy_ss[32];
        add3InPlaceInv32QRange(dst, a_buf, b_buf, 0, 160, dummy_ss);
        return;
    }
    const float16_t *sa_all = (const float16_t *)a_buf;
    const int8_t    *qa_all = (const int8_t *)(a_buf + 10240u);
    const float16_t *sb_all = (const float16_t *)b_buf;
    const int8_t    *qb_all = (const int8_t *)(b_buf + 10240u);
    for (int blk = 0; blk < 160; blk++) {
        size_t bo = (size_t)blk * 32u;
        float16x8_t sa0 = vld1q_f16(sa_all + bo),      sa1 = vld1q_f16(sa_all + bo + 8);
        float16x8_t sa2 = vld1q_f16(sa_all + bo + 16), sa3 = vld1q_f16(sa_all + bo + 24);
        float16x8_t sb0 = vld1q_f16(sb_all + bo),      sb1 = vld1q_f16(sb_all + bo + 8);
        float16x8_t sb2 = vld1q_f16(sb_all + bo + 16), sb3 = vld1q_f16(sb_all + bo + 24);
        int c0 = blk * 32;
        for (int r = 0; r < 32; r++) {
            size_t o = (size_t)(c0 + r) * 32u;
            int8x16_t qa01 = vld1q_s8(qa_all + o),      qa23 = vld1q_s8(qa_all + o + 16);
            int8x16_t qb01 = vld1q_s8(qb_all + o),      qb23 = vld1q_s8(qb_all + o + 16);
            vst1q_f16((float16_t *)(dst + o),      vfmaq_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa01))),  sa0), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb01))),  sb0));
            vst1q_f16((float16_t *)(dst + o + 8),  vfmaq_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa01))), sa1), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb01))), sb1));
            vst1q_f16((float16_t *)(dst + o + 16), vfmaq_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(qa23))),  sa2), vcvtq_f16_s16(vmovl_s8(vget_low_s8(qb23))),  sb2));
            vst1q_f16((float16_t *)(dst + o + 24), vfmaq_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(qa23))), sa3), vcvtq_f16_s16(vmovl_s8(vget_high_s8(qb23))), sb3));
        }
    }
}

static inline void packHi16From32ToANE(const _Float16 *x, _Float16 *dst_ane, int64_t sc) {
    for (int c = 0; c < TP2_HID; c++) {
        size_t o = (size_t)c * 32u + 16u;
        float16_t *d = (float16_t *)(dst_ane + (size_t)c * (size_t)sc);
        vst1q_f16(d,     vld1q_f16((const float16_t *)(x + o)));
        vst1q_f16(d + 8, vld1q_f16((const float16_t *)(x + o + 8)));
    }
}

static inline void add3AndPackANEInv(_Float16 *x, const _Float16 *r0, const _Float16 *r1,
                                     _Float16 *dst_ane, int64_t sc, float *inv, int T) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    if (T == 8) {
        float32x4_t s0b = vdupq_n_f32(0.0f), s1b = vdupq_n_f32(0.0f);
        float32x4_t s0c = vdupq_n_f32(0.0f), s1c = vdupq_n_f32(0.0f);
        float32x4_t s0d = vdupq_n_f32(0.0f), s1d = vdupq_n_f32(0.0f);
        for (int c = 0; c < TP2_HID; c += 4) {
            size_t o0 = (size_t)c * 8u, o1 = o0 + 8u, o2 = o0 + 16u, o3 = o0 + 24u;
            size_t d0 = (size_t)c * (size_t)sc, d1 = d0 + (size_t)sc, d2 = d1 + (size_t)sc, d3 = d2 + (size_t)sc;
            float16x8_t va = vaddq_f16(vld1q_f16((const float16_t *)(x + o0)), vaddq_f16(vld1q_f16((const float16_t *)(r0 + o0)), vld1q_f16((const float16_t *)(r1 + o0))));
            float16x8_t vb = vaddq_f16(vld1q_f16((const float16_t *)(x + o1)), vaddq_f16(vld1q_f16((const float16_t *)(r0 + o1)), vld1q_f16((const float16_t *)(r1 + o1))));
            float16x8_t vc = vaddq_f16(vld1q_f16((const float16_t *)(x + o2)), vaddq_f16(vld1q_f16((const float16_t *)(r0 + o2)), vld1q_f16((const float16_t *)(r1 + o2))));
            float16x8_t vd = vaddq_f16(vld1q_f16((const float16_t *)(x + o3)), vaddq_f16(vld1q_f16((const float16_t *)(r0 + o3)), vld1q_f16((const float16_t *)(r1 + o3))));
            vst1q_f16((float16_t *)(x + o0), va); vst1q_f16((float16_t *)(dst_ane + d0), va);
            vst1q_f16((float16_t *)(x + o1), vb); vst1q_f16((float16_t *)(dst_ane + d1), vb);
            vst1q_f16((float16_t *)(x + o2), vc); vst1q_f16((float16_t *)(dst_ane + d2), vc);
            vst1q_f16((float16_t *)(x + o3), vd); vst1q_f16((float16_t *)(dst_ane + d3), vd);
            float32x4_t la = vcvt_f32_f16(vget_low_f16(va)), ha = vcvt_f32_f16(vget_high_f16(va));
            float32x4_t lb = vcvt_f32_f16(vget_low_f16(vb)), hb = vcvt_f32_f16(vget_high_f16(vb));
            float32x4_t lc = vcvt_f32_f16(vget_low_f16(vc)), hc = vcvt_f32_f16(vget_high_f16(vc));
            float32x4_t ld = vcvt_f32_f16(vget_low_f16(vd)), hd = vcvt_f32_f16(vget_high_f16(vd));
            s0  = vfmaq_f32(s0,  la, la); s1  = vfmaq_f32(s1,  ha, ha);
            s0b = vfmaq_f32(s0b, lb, lb); s1b = vfmaq_f32(s1b, hb, hb);
            s0c = vfmaq_f32(s0c, lc, lc); s1c = vfmaq_f32(s1c, hc, hc);
            s0d = vfmaq_f32(s0d, ld, ld); s1d = vfmaq_f32(s1d, hd, hd);
        }
        s0 = vaddq_f32(vaddq_f32(s0, s0b), vaddq_f32(s0c, s0d));
        s1 = vaddq_f32(vaddq_f32(s1, s1b), vaddq_f32(s1c, s1d));
    } else {
        for (int c = 0; c < TP2_HID; c++) {
            size_t o = (size_t)c * (size_t)T;
            float16_t *d = (float16_t *)(dst_ane + (size_t)c * sc);
            float16x8_t v0 = vaddq_f16(vld1q_f16((const float16_t *)(x + o)),
                                       vaddq_f16(vld1q_f16((const float16_t *)(r0 + o)),
                                                 vld1q_f16((const float16_t *)(r1 + o))));
            float16x8_t v1 = vaddq_f16(vld1q_f16((const float16_t *)(x + o + 8)),
                                       vaddq_f16(vld1q_f16((const float16_t *)(r0 + o + 8)),
                                                 vld1q_f16((const float16_t *)(r1 + o + 8))));
            vst1q_f16((float16_t *)(x + o), v0);     vst1q_f16((float16_t *)(x + o + 8), v1);
            vst1q_f16(d, v0);                        vst1q_f16(d + 8, v1);
            float32x4_t a0 = vcvt_f32_f16(vget_low_f16(v0)), a1 = vcvt_f32_f16(vget_high_f16(v0));
            float32x4_t a2 = vcvt_f32_f16(vget_low_f16(v1)), a3 = vcvt_f32_f16(vget_high_f16(v1));
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
        }
    }
    float tmp[16];
    vst1q_f32(tmp, s0); vst1q_f32(tmp + 4, s1);
    if (T == 16) { vst1q_f32(tmp + 8, s2); vst1q_f32(tmp + 12, s3); }
    for (int t = 0; t < T; t++) inv[t] = 1.0f / sqrtf(tmp[t] / (float)TP2_HID + 1e-6f);
}

static inline void add3InPlaceInv(_Float16 *x, const _Float16 *r0, const _Float16 *r1, float *inv, int T) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    if (T == 8) {
        float32x4_t s0b = vdupq_n_f32(0.0f), s1b = vdupq_n_f32(0.0f);
        float32x4_t s0c = vdupq_n_f32(0.0f), s1c = vdupq_n_f32(0.0f);
        float32x4_t s0d = vdupq_n_f32(0.0f), s1d = vdupq_n_f32(0.0f);
        for (int c = 0; c < TP2_HID; c += 4) {
            size_t o0 = (size_t)c * 8u, o1 = o0 + 8u, o2 = o0 + 16u, o3 = o0 + 24u;
            float16x8_t va = vaddq_f16(vld1q_f16((const float16_t *)(x + o0)), vaddq_f16(vld1q_f16((const float16_t *)(r0 + o0)), vld1q_f16((const float16_t *)(r1 + o0))));
            float16x8_t vb = vaddq_f16(vld1q_f16((const float16_t *)(x + o1)), vaddq_f16(vld1q_f16((const float16_t *)(r0 + o1)), vld1q_f16((const float16_t *)(r1 + o1))));
            float16x8_t vc = vaddq_f16(vld1q_f16((const float16_t *)(x + o2)), vaddq_f16(vld1q_f16((const float16_t *)(r0 + o2)), vld1q_f16((const float16_t *)(r1 + o2))));
            float16x8_t vd = vaddq_f16(vld1q_f16((const float16_t *)(x + o3)), vaddq_f16(vld1q_f16((const float16_t *)(r0 + o3)), vld1q_f16((const float16_t *)(r1 + o3))));
            vst1q_f16((float16_t *)(x + o0), va); vst1q_f16((float16_t *)(x + o1), vb);
            vst1q_f16((float16_t *)(x + o2), vc); vst1q_f16((float16_t *)(x + o3), vd);
            float32x4_t la = vcvt_f32_f16(vget_low_f16(va)), ha = vcvt_f32_f16(vget_high_f16(va));
            float32x4_t lb = vcvt_f32_f16(vget_low_f16(vb)), hb = vcvt_f32_f16(vget_high_f16(vb));
            float32x4_t lc = vcvt_f32_f16(vget_low_f16(vc)), hc = vcvt_f32_f16(vget_high_f16(vc));
            float32x4_t ld = vcvt_f32_f16(vget_low_f16(vd)), hd = vcvt_f32_f16(vget_high_f16(vd));
            s0  = vfmaq_f32(s0,  la, la); s1  = vfmaq_f32(s1,  ha, ha);
            s0b = vfmaq_f32(s0b, lb, lb); s1b = vfmaq_f32(s1b, hb, hb);
            s0c = vfmaq_f32(s0c, lc, lc); s1c = vfmaq_f32(s1c, hc, hc);
            s0d = vfmaq_f32(s0d, ld, ld); s1d = vfmaq_f32(s1d, hd, hd);
        }
        s0 = vaddq_f32(vaddq_f32(s0, s0b), vaddq_f32(s0c, s0d));
        s1 = vaddq_f32(vaddq_f32(s1, s1b), vaddq_f32(s1c, s1d));
    } else {
        for (int c = 0; c < TP2_HID; c++) {
            size_t o = (size_t)c * (size_t)T;
            float16x8_t v0 = vaddq_f16(vld1q_f16((const float16_t *)(x + o)),
                                       vaddq_f16(vld1q_f16((const float16_t *)(r0 + o)),
                                                 vld1q_f16((const float16_t *)(r1 + o))));
            float16x8_t v1 = vaddq_f16(vld1q_f16((const float16_t *)(x + o + 8)),
                                       vaddq_f16(vld1q_f16((const float16_t *)(r0 + o + 8)),
                                                 vld1q_f16((const float16_t *)(r1 + o + 8))));
            vst1q_f16((float16_t *)(x + o), v0); vst1q_f16((float16_t *)(x + o + 8), v1);
            float32x4_t a0 = vcvt_f32_f16(vget_low_f16(v0)), a1 = vcvt_f32_f16(vget_high_f16(v0));
            float32x4_t a2 = vcvt_f32_f16(vget_low_f16(v1)), a3 = vcvt_f32_f16(vget_high_f16(v1));
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
        }
    }
    float tmp[16];
    vst1q_f32(tmp, s0); vst1q_f32(tmp + 4, s1);
    if (T == 16) { vst1q_f32(tmp + 8, s2); vst1q_f32(tmp + 12, s3); }
    for (int t = 0; t < T; t++) inv[t] = 1.0f / sqrtf(tmp[t] / (float)TP2_HID + 1e-6f);
}

// Zero-copy T=16 variants: r1_lo holds channels [0..2559] (80 KB), r1_hi holds [2560..5119] (80 KB).
static inline void add3AndPackANEInvSplit16(_Float16 *x, const _Float16 *r0,
                                            const _Float16 *r1_lo, const _Float16 *r1_hi,
                                            _Float16 *dst_ane, int64_t sc, float *inv) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    const int HALF_C = TP2_HID / 2;
    for (int c = 0; c < TP2_HID; c++) {
        size_t o = (size_t)c * 16u;
        const _Float16 *p1 = (c < HALF_C) ? (r1_lo + o) : (r1_hi + (size_t)(c - HALF_C) * 16u);
        float16_t *d = (float16_t *)(dst_ane + (size_t)c * sc);
        float16x8_t v0 = vaddq_f16(vld1q_f16((const float16_t *)(x + o)),
                                   vaddq_f16(vld1q_f16((const float16_t *)(r0 + o)),
                                             vld1q_f16((const float16_t *)p1)));
        float16x8_t v1 = vaddq_f16(vld1q_f16((const float16_t *)(x + o + 8)),
                                   vaddq_f16(vld1q_f16((const float16_t *)(r0 + o + 8)),
                                             vld1q_f16((const float16_t *)(p1 + 8))));
        vst1q_f16((float16_t *)(x + o), v0); vst1q_f16((float16_t *)(x + o + 8), v1);
        vst1q_f16(d, v0);                    vst1q_f16(d + 8, v1);
        float32x4_t a0 = vcvt_f32_f16(vget_low_f16(v0)), a1 = vcvt_f32_f16(vget_high_f16(v0));
        float32x4_t a2 = vcvt_f32_f16(vget_low_f16(v1)), a3 = vcvt_f32_f16(vget_high_f16(v1));
        s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
        s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
    }
    float tmp[16];
    vst1q_f32(tmp, s0); vst1q_f32(tmp + 4, s1); vst1q_f32(tmp + 8, s2); vst1q_f32(tmp + 12, s3);
    for (int t = 0; t < 16; t++) inv[t] = 1.0f / sqrtf(tmp[t] / (float)TP2_HID + 1e-6f);
}

static inline void add3InPlaceInvSplit16(_Float16 *x, const _Float16 *r0,
                                         const _Float16 *r1_lo, const _Float16 *r1_hi, float *inv) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f), s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    float32x4_t t0 = vdupq_n_f32(0.0f), t1 = vdupq_n_f32(0.0f), t2 = vdupq_n_f32(0.0f), t3 = vdupq_n_f32(0.0f);
    const int HALF_C = TP2_HID / 2;
    for (int half_idx = 0; half_idx < 2; half_idx++) {
        _Float16 *xh = x + (size_t)half_idx * (size_t)HALF_C * 16u;
        const _Float16 *r0h = r0 + (size_t)half_idx * (size_t)HALF_C * 16u;
        const _Float16 *r1h = (half_idx == 0) ? r1_lo : r1_hi;
        for (int c = 0; c < HALF_C; c += 2) {
            size_t o0 = (size_t)c * 16u, o1 = o0 + 16u;
            float16x8_t v0 = vaddq_f16(vld1q_f16((const float16_t *)(xh + o0)),     vaddq_f16(vld1q_f16((const float16_t *)(r0h + o0)),     vld1q_f16((const float16_t *)(r1h + o0))));
            float16x8_t v1 = vaddq_f16(vld1q_f16((const float16_t *)(xh + o0 + 8)), vaddq_f16(vld1q_f16((const float16_t *)(r0h + o0 + 8)), vld1q_f16((const float16_t *)(r1h + o0 + 8))));
            float16x8_t w0 = vaddq_f16(vld1q_f16((const float16_t *)(xh + o1)),     vaddq_f16(vld1q_f16((const float16_t *)(r0h + o1)),     vld1q_f16((const float16_t *)(r1h + o1))));
            float16x8_t w1 = vaddq_f16(vld1q_f16((const float16_t *)(xh + o1 + 8)), vaddq_f16(vld1q_f16((const float16_t *)(r0h + o1 + 8)), vld1q_f16((const float16_t *)(r1h + o1 + 8))));
            vst1q_f16((float16_t *)(xh + o0), v0); vst1q_f16((float16_t *)(xh + o0 + 8), v1);
            vst1q_f16((float16_t *)(xh + o1), w0); vst1q_f16((float16_t *)(xh + o1 + 8), w1);
            float32x4_t a0 = vcvt_f32_f16(vget_low_f16(v0)), a1 = vcvt_f32_f16(vget_high_f16(v0));
            float32x4_t a2 = vcvt_f32_f16(vget_low_f16(v1)), a3 = vcvt_f32_f16(vget_high_f16(v1));
            float32x4_t b0 = vcvt_f32_f16(vget_low_f16(w0)), b1 = vcvt_f32_f16(vget_high_f16(w0));
            float32x4_t b2 = vcvt_f32_f16(vget_low_f16(w1)), b3 = vcvt_f32_f16(vget_high_f16(w1));
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1); s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
            t0 = vfmaq_f32(t0, b0, b0); t1 = vfmaq_f32(t1, b1, b1); t2 = vfmaq_f32(t2, b2, b2); t3 = vfmaq_f32(t3, b3, b3);
        }
    }
    float tmp[16];
    vst1q_f32(tmp,      vaddq_f32(s0, t0)); vst1q_f32(tmp + 4,  vaddq_f32(s1, t1));
    vst1q_f32(tmp + 8,  vaddq_f32(s2, t2)); vst1q_f32(tmp + 12, vaddq_f32(s3, t3));
    for (int t = 0; t < 16; t++) inv[t] = 1.0f / sqrtf(tmp[t] / (float)TP2_HID + 1e-6f);
}

static inline void add3AndPackANESplit16(_Float16 *x, const _Float16 *r0,
                                         const _Float16 *r1_lo, const _Float16 *r1_hi,
                                         _Float16 *dst_ane, int64_t sc) {
    const int HALF_C = TP2_HID / 2;
    for (int c = 0; c < TP2_HID; c++) {
        size_t o = (size_t)c * 16u;
        const _Float16 *p1 = (c < HALF_C) ? (r1_lo + o) : (r1_hi + (size_t)(c - HALF_C) * 16u);
        float16_t *d = (float16_t *)(dst_ane + (size_t)c * sc);
        float16x8_t v0 = vaddq_f16(vld1q_f16((const float16_t *)(x + o)),
                                   vaddq_f16(vld1q_f16((const float16_t *)(r0 + o)),
                                             vld1q_f16((const float16_t *)p1)));
        float16x8_t v1 = vaddq_f16(vld1q_f16((const float16_t *)(x + o + 8)),
                                   vaddq_f16(vld1q_f16((const float16_t *)(r0 + o + 8)),
                                             vld1q_f16((const float16_t *)(p1 + 8))));
        vst1q_f16((float16_t *)(x + o), v0); vst1q_f16((float16_t *)(x + o + 8), v1);
        vst1q_f16(d, v0);                    vst1q_f16(d + 8, v1);
    }
}

static inline void sumAneAndGpuFFN(const _Float16 *y_ane, int64_t sc, const _Float16 *y_gpu, _Float16 *dst, int T) {
    if (T == 8) {
        for (int c = 0; c < TP2_HID; c += 4) {
            size_t a0 = (size_t)c * (size_t)sc, a1 = a0 + (size_t)sc, a2 = a1 + (size_t)sc, a3 = a2 + (size_t)sc;
            size_t g0 = (size_t)c * 8u;
            vst1q_f16((float16_t *)(dst + g0),      vaddq_f16(vld1q_f16((const float16_t *)(y_ane + a0)), vld1q_f16((const float16_t *)(y_gpu + g0))));
            vst1q_f16((float16_t *)(dst + g0 + 8u), vaddq_f16(vld1q_f16((const float16_t *)(y_ane + a1)), vld1q_f16((const float16_t *)(y_gpu + g0 + 8u))));
            vst1q_f16((float16_t *)(dst + g0 + 16u),vaddq_f16(vld1q_f16((const float16_t *)(y_ane + a2)), vld1q_f16((const float16_t *)(y_gpu + g0 + 16u))));
            vst1q_f16((float16_t *)(dst + g0 + 24u),vaddq_f16(vld1q_f16((const float16_t *)(y_ane + a3)), vld1q_f16((const float16_t *)(y_gpu + g0 + 24u))));
        }
        return;
    }
    for (int c = 0; c < TP2_HID; c++) {
        const float16_t *sa = (const float16_t *)(y_ane + (size_t)c * sc);
        const float16_t *sg = (const float16_t *)(y_gpu + (size_t)c * T);
        float16_t *d = (float16_t *)(dst + (size_t)c * T);
        for (int t = 0; t < T; t += 8) {
            vst1q_f16(d + t, vaddq_f16(vld1q_f16(sa + t), vld1q_f16(sg + t)));
        }
    }
}

static inline void packPair128ToANE(const _Float16 *src128, _Float16 *dst_a, _Float16 *dst_b, int64_t sc) {
    for (int c = 0; c < TP2_HID; c++) {
        const float16_t *s = (const float16_t *)(src128 + (size_t)c * 128u);
        float16_t *da = (float16_t *)(dst_a + (size_t)c * sc);
        float16_t *db = (float16_t *)(dst_b + (size_t)c * sc);
        for (int t = 0; t < 64; t += 8) {
            vst1q_f16(da + t, vld1q_f16(s + t));
            vst1q_f16(db + t, vld1q_f16(s + 64 + t));
        }
    }
}

static inline void unpackPairANE128(const _Float16 *src_a, const _Float16 *src_b, int64_t sc, _Float16 *dst128) {
    for (int c = 0; c < TP2_HID; c++) {
        const float16_t *sa = (const float16_t *)(src_a + (size_t)c * sc);
        const float16_t *sb = (const float16_t *)(src_b + (size_t)c * sc);
        float16_t *d = (float16_t *)(dst128 + (size_t)c * 128u);
        for (int t = 0; t < 64; t += 8) {
            vst1q_f16(d + t,      vld1q_f16(sa + t));
            vst1q_f16(d + 64 + t, vld1q_f16(sb + t));
        }
    }
}

static inline void copyTwo64To128(const _Float16 *src_a, const _Float16 *src_b, _Float16 *dst128) {
    for (int c = 0; c < TP2_HID; c++) {
        const float16_t *sa = (const float16_t *)(src_a + (size_t)c * 64u);
        const float16_t *sb = (const float16_t *)(src_b + (size_t)c * 64u);
        float16_t *d = (float16_t *)(dst128 + (size_t)c * 128u);
        for (int t = 0; t < 64; t += 8) {
            vst1q_f16(d + t,      vld1q_f16(sa + t));
            vst1q_f16(d + 64 + t, vld1q_f16(sb + t));
        }
    }
}

// Fused x128_half += m128_half + recv_half AND simultaneous pack into ANE pair buffers (xa, xb) for 2560 channels.
static inline void add3AndPackPair128Half(_Float16 *x_h, const _Float16 *m_h, const _Float16 *r_h,
                                          _Float16 *xa_h, _Float16 *xb_h, int64_t xst) {
    for (int c = 0; c < TP2_HID / 2; c++) {
        float16_t *xp = (float16_t *)(x_h + (size_t)c * 128u);
        const float16_t *mp = (const float16_t *)(m_h + (size_t)c * 128u);
        const float16_t *rp = (const float16_t *)(r_h + (size_t)c * 128u);
        float16_t *da = (float16_t *)(xa_h + (size_t)c * xst);
        float16_t *db = (float16_t *)(xb_h + (size_t)c * xst);
        for (int t = 0; t < 64; t += 8) {
            float16x8_t va = vaddq_f16(vld1q_f16(xp + t), vaddq_f16(vld1q_f16(mp + t), vld1q_f16(rp + t)));
            float16x8_t vb = vaddq_f16(vld1q_f16(xp + 64 + t), vaddq_f16(vld1q_f16(mp + 64 + t), vld1q_f16(rp + 64 + t)));
            vst1q_f16(xp + t, va);
            vst1q_f16(xp + 64 + t, vb);
            vst1q_f16(da + t, va);
            vst1q_f16(db + t, vb);
        }
    }
}

// Direct unpack from ANE pair outputs (ya, yb) [+ optional GPU FFN slice f128] straight into RDMA send_buf (2560 ch).
static inline void packAnePairToSendHalf(const _Float16 *ya_h, const _Float16 *yb_h, int64_t yst,
                                         const _Float16 *fg_h, _Float16 *send_buf) {
    if (!fg_h) {
        for (int c = 0; c < TP2_HID / 2; c++) {
            const float16_t *sa = (const float16_t *)(ya_h + (size_t)c * yst);
            const float16_t *sb = (const float16_t *)(yb_h + (size_t)c * yst);
            float16_t *d = (float16_t *)(send_buf + (size_t)c * 128u);
            for (int t = 0; t < 64; t += 8) {
                vst1q_f16(d + t,      vld1q_f16(sa + t));
                vst1q_f16(d + 64 + t, vld1q_f16(sb + t));
            }
        }
    } else {
        for (int c = 0; c < TP2_HID / 2; c++) {
            const float16_t *sa = (const float16_t *)(ya_h + (size_t)c * yst);
            const float16_t *sb = (const float16_t *)(yb_h + (size_t)c * yst);
            const float16_t *fg = (const float16_t *)(fg_h + (size_t)c * 128u);
            float16_t *d = (float16_t *)(send_buf + (size_t)c * 128u);
            for (int t = 0; t < 64; t += 8) {
                vst1q_f16(d + t,      vaddq_f16(vld1q_f16(sa + t), vld1q_f16(fg + t)));
                vst1q_f16(d + 64 + t, vaddq_f16(vld1q_f16(sb + t), vld1q_f16(fg + 64 + t)));
            }
        }
    }
}

// Fused x256_q += m256_q + recv_q AND simultaneous pack into 4x64 ANE quad buffers (x0..x3) for 1280 channels (1 quarter = 640 KB).
static inline void add3AndPackQuad256Quarter(_Float16 *x_q, const _Float16 *m_q, const _Float16 *r_q,
                                             _Float16 *x0_q, _Float16 *x1_q, _Float16 *x2_q, _Float16 *x3_q, int64_t xst) {
    for (int c = 0; c < TP2_HID / 4; c++) {
        float16_t *xp = (float16_t *)(x_q + (size_t)c * 256u);
        const float16_t *mp = (const float16_t *)(m_q + (size_t)c * 256u);
        const float16_t *rp = (const float16_t *)(r_q + (size_t)c * 256u);
        float16_t *d0 = (float16_t *)(x0_q + (size_t)c * xst);
        float16_t *d1 = (float16_t *)(x1_q + (size_t)c * xst);
        float16_t *d2 = (float16_t *)(x2_q + (size_t)c * xst);
        float16_t *d3 = (float16_t *)(x3_q + (size_t)c * xst);
        for (int t = 0; t < 64; t += 8) {
            float16x8_t v0 = vaddq_f16(vld1q_f16(xp + t),       vaddq_f16(vld1q_f16(mp + t),       vld1q_f16(rp + t)));
            float16x8_t v1 = vaddq_f16(vld1q_f16(xp + 64 + t),  vaddq_f16(vld1q_f16(mp + 64 + t),  vld1q_f16(rp + 64 + t)));
            float16x8_t v2 = vaddq_f16(vld1q_f16(xp + 128 + t), vaddq_f16(vld1q_f16(mp + 128 + t), vld1q_f16(rp + 128 + t)));
            float16x8_t v3 = vaddq_f16(vld1q_f16(xp + 192 + t), vaddq_f16(vld1q_f16(mp + 192 + t), vld1q_f16(rp + 192 + t)));
            vst1q_f16(xp + t, v0); vst1q_f16(xp + 64 + t, v1); vst1q_f16(xp + 128 + t, v2); vst1q_f16(xp + 192 + t, v3);
            vst1q_f16(d0 + t, v0); vst1q_f16(d1 + t, v1); vst1q_f16(d2 + t, v2); vst1q_f16(d3 + t, v3);
        }
    }
}

// Direct unpack from ANE quad outputs (y0..y3) [+ optional GPU FFN slice f256] straight into RDMA send_buf (1280 ch = 640 KB).
static inline void packAneQuadToSendQuarter(const _Float16 *y0_q, const _Float16 *y1_q, const _Float16 *y2_q, const _Float16 *y3_q,
                                            int64_t yst, const _Float16 *fg_q, _Float16 *send_buf) {
    if (!fg_q) {
        for (int c = 0; c < TP2_HID / 4; c++) {
            const float16_t *s0 = (const float16_t *)(y0_q + (size_t)c * yst);
            const float16_t *s1 = (const float16_t *)(y1_q + (size_t)c * yst);
            const float16_t *s2 = (const float16_t *)(y2_q + (size_t)c * yst);
            const float16_t *s3 = (const float16_t *)(y3_q + (size_t)c * yst);
            float16_t *d = (float16_t *)(send_buf + (size_t)c * 256u);
            for (int t = 0; t < 64; t += 8) {
                vst1q_f16(d + t,       vld1q_f16(s0 + t));
                vst1q_f16(d + 64 + t,  vld1q_f16(s1 + t));
                vst1q_f16(d + 128 + t, vld1q_f16(s2 + t));
                vst1q_f16(d + 192 + t, vld1q_f16(s3 + t));
            }
        }
    } else {
        for (int c = 0; c < TP2_HID / 4; c++) {
            const float16_t *s0 = (const float16_t *)(y0_q + (size_t)c * yst);
            const float16_t *s1 = (const float16_t *)(y1_q + (size_t)c * yst);
            const float16_t *s2 = (const float16_t *)(y2_q + (size_t)c * yst);
            const float16_t *s3 = (const float16_t *)(y3_q + (size_t)c * yst);
            const float16_t *fg = (const float16_t *)(fg_q + (size_t)c * 256u);
            float16_t *d = (float16_t *)(send_buf + (size_t)c * 256u);
            for (int t = 0; t < 64; t += 8) {
                vst1q_f16(d + t,       vaddq_f16(vld1q_f16(s0 + t), vld1q_f16(fg + t)));
                vst1q_f16(d + 64 + t,  vaddq_f16(vld1q_f16(s1 + t), vld1q_f16(fg + 64 + t)));
                vst1q_f16(d + 128 + t, vaddq_f16(vld1q_f16(s2 + t), vld1q_f16(fg + 128 + t)));
                vst1q_f16(d + 192 + t, vaddq_f16(vld1q_f16(s3 + t), vld1q_f16(fg + 192 + t)));
            }
        }
    }
}

// Pack 1280-ch quarter of x256 (hot in L2 after add3InPlace) into 4x64 ANE quad IOSurfaces (overlaps next quarter's RDMA!).
static inline void packQuad256Quarter(const _Float16 *x_q,
                                      _Float16 *x0_q, _Float16 *x1_q, _Float16 *x2_q, _Float16 *x3_q, int64_t xst) {
    for (int c = 0; c < TP2_HID / 4; c++) {
        const float16_t *xp = (const float16_t *)(x_q + (size_t)c * 256u);
        float16_t *d0 = (float16_t *)(x0_q + (size_t)c * xst);
        float16_t *d1 = (float16_t *)(x1_q + (size_t)c * xst);
        float16_t *d2 = (float16_t *)(x2_q + (size_t)c * xst);
        float16_t *d3 = (float16_t *)(x3_q + (size_t)c * xst);
        for (int t = 0; t < 64; t += 8) {
            vst1q_f16(d0 + t, vld1q_f16(xp + t));
            vst1q_f16(d1 + t, vld1q_f16(xp + 64 + t));
            vst1q_f16(d2 + t, vld1q_f16(xp + 128 + t));
            vst1q_f16(d3 + t, vld1q_f16(xp + 192 + t));
        }
    }
}
static _Float16 s_qtmp[2][(size_t)(TP2_HID / 4) * 256u] __attribute__((aligned(64)));

static inline void add3AndCopy512Slice(_Float16 *x_s, const _Float16 *m_s, const _Float16 *r_s,
                                       _Float16 *ax_s, int64_t xst, int n_ch) {
    if (xst == 512 && x_s == ax_s) {
        size_t n = (size_t)n_ch * 512u;
        for (size_t i = 0; i < n; i += 8) {
            float16x8_t v = vaddq_f16(vld1q_f16((const float16_t *)(x_s + i)),
                                      vaddq_f16(vld1q_f16((const float16_t *)(m_s + i)),
                                                vld1q_f16((const float16_t *)(r_s + i))));
            vst1q_f16((float16_t *)(x_s + i), v);
        }
    } else if (xst == 512) {
        size_t n = (size_t)n_ch * 512u;
        for (size_t i = 0; i < n; i += 8) {
            float16x8_t v = vaddq_f16(vld1q_f16((const float16_t *)(x_s + i)),
                                      vaddq_f16(vld1q_f16((const float16_t *)(m_s + i)),
                                                vld1q_f16((const float16_t *)(r_s + i))));
            vst1q_f16((float16_t *)(x_s + i), v);
            vst1q_f16((float16_t *)(ax_s + i), v);
        }
    } else {
        for (int c = 0; c < n_ch; c++) {
            float16_t *xp = (float16_t *)(x_s + (size_t)c * 512u);
            const float16_t *mp = (const float16_t *)(m_s + (size_t)c * 512u);
            const float16_t *rp = (const float16_t *)(r_s + (size_t)c * 512u);
            float16_t *da = (float16_t *)(ax_s + (size_t)c * xst);
            for (int t = 0; t < 512; t += 8) {
                float16x8_t v = vaddq_f16(vld1q_f16(xp + t), vaddq_f16(vld1q_f16(mp + t), vld1q_f16(rp + t)));
                vst1q_f16(xp + t, v);
                vst1q_f16(da + t, v);
            }
        }
    }
}

// ---- Fast NEON Block-32 Q6 RDMA compression for runPrefill2048 (26 B/32 elems -> 1,064,960 B/half = 2x less RDMA!) ---
static inline void quantQ6_512Slice(const _Float16 *src, uint8_t *dst, size_t n_blocks) {
    const float32x4_t v32 = vdupq_n_f32(32.0f);
    const int32x4_t vmin1 = vdupq_n_s32(1), vmax63 = vdupq_n_s32(63);
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    for (size_t b = 0; b < n_blocks; b++, src += 32, dst += 26) {
        float16x8_t h0 = vld1q_f16((const float16_t *)src);
        float16x8_t h1 = vld1q_f16((const float16_t *)(src + 8));
        float16x8_t h2 = vld1q_f16((const float16_t *)(src + 16));
        float16x8_t h3 = vld1q_f16((const float16_t *)(src + 24));
        float16x8_t am = vmaxq_f16(vmaxq_f16(vabsq_f16(h0), vabsq_f16(h1)),
                                   vmaxq_f16(vabsq_f16(h2), vabsq_f16(h3)));
        float mx = (float)vmaxvq_f16(am);
        float sc = (mx > 1e-6f) ? (mx * (1.0f / 31.0f)) : 1.0f;
        float inv = (mx > 1e-6f) ? (31.0f / mx) : 0.0f;
        *(_Float16 *)dst = (_Float16)sc;
        float32x4_t vi = vdupq_n_f32(inv);
        int32x4_t i0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vfmaq_f32(v32, vcvt_f32_f16(vget_low_f16(h0)),  vi)), vmin1), vmax63);
        int32x4_t i1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vfmaq_f32(v32, vcvt_f32_f16(vget_high_f16(h0)), vi)), vmin1), vmax63);
        int32x4_t i2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vfmaq_f32(v32, vcvt_f32_f16(vget_low_f16(h1)),  vi)), vmin1), vmax63);
        int32x4_t i3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vfmaq_f32(v32, vcvt_f32_f16(vget_high_f16(h1)), vi)), vmin1), vmax63);
        int32x4_t i4 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vfmaq_f32(v32, vcvt_f32_f16(vget_low_f16(h2)),  vi)), vmin1), vmax63);
        int32x4_t i5 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vfmaq_f32(v32, vcvt_f32_f16(vget_high_f16(h2)), vi)), vmin1), vmax63);
        int32x4_t i6 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vfmaq_f32(v32, vcvt_f32_f16(vget_low_f16(h3)),  vi)), vmin1), vmax63);
        int32x4_t i7 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vfmaq_f32(v32, vcvt_f32_f16(vget_high_f16(h3)), vi)), vmin1), vmax63);
        uint16x8_t u0 = vcombine_u16(vqmovun_s32(i0), vqmovun_s32(i1));
        uint16x8_t u1 = vcombine_u16(vqmovun_s32(i2), vqmovun_s32(i3));
        uint16x8_t u2 = vcombine_u16(vqmovun_s32(i4), vqmovun_s32(i5));
        uint16x8_t u3 = vcombine_u16(vqmovun_s32(i6), vqmovun_s32(i7));
        uint8x16_t q0 = vcombine_u8(vmovn_u16(u0), vmovn_u16(u1));
        uint8x16_t q1 = vcombine_u8(vmovn_u16(u2), vmovn_u16(u3));
        uint8x16_t ev = vuzp1q_u8(q0, q1);
        uint8x16_t od = vuzp2q_u8(q0, q1);
        vst1q_u8(dst + 2, vorrq_u8(vandq_u8(ev, v0f), vshlq_n_u8(vandq_u8(od, v0f), 4)));
        uint8x16_t h01 = vorrq_u8(vshrq_n_u8(ev, 4), vshlq_n_u8(vshrq_n_u8(od, 4), 2));
        uint8x8_t hl = vuzp1_u8(vget_low_u8(h01), vget_high_u8(h01));
        uint8x8_t hh = vuzp2_u8(vget_low_u8(h01), vget_high_u8(h01));
        vst1_u8(dst + 18, vorr_u8(hl, vshl_n_u8(hh, 4)));
    }
}

static inline void dequantQ6_32(const uint8_t *rp, float16x8_t *r0, float16x8_t *r1, float16x8_t *r2, float16x8_t *r3) {
    float16x8_t vsc = vdupq_n_f16(*(const float16_t *)rp);
    uint8x16_t lo = vld1q_u8(rp + 2);
    uint8x8_t  hi = vld1_u8(rp + 18);
    uint8x16_t el = vandq_u8(lo, vdupq_n_u8(0x0Fu));
    uint8x16_t ol = vshrq_n_u8(lo, 4);
    uint8x8_t hev = vand_u8(hi, vdup_n_u8(0x0Fu));
    uint8x8_t hod = vshr_n_u8(hi, 4);
    uint8x16_t h01 = vcombine_u8(vzip1_u8(hev, hod), vzip2_u8(hev, hod));
    uint8x16_t qe = vorrq_u8(el, vshlq_n_u8(vandq_u8(h01, vdupq_n_u8(0x03u)), 4));
    uint8x16_t qo = vorrq_u8(ol, vshlq_n_u8(vshrq_n_u8(h01, 2), 4));
    uint8x16_t q0 = vzip1q_u8(qe, qo);
    uint8x16_t q1 = vzip2q_u8(qe, qo);
    int16x8_t v32 = vdupq_n_s16(32);
    *r0 = vmulq_f16(vcvtq_f16_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q0))),  v32)), vsc);
    *r1 = vmulq_f16(vcvtq_f16_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q0))), v32)), vsc);
    *r2 = vmulq_f16(vcvtq_f16_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q1))),  v32)), vsc);
    *r3 = vmulq_f16(vcvtq_f16_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q1))), v32)), vsc);
}

static inline void add3InPlace512SliceQ6(_Float16 *x_s, const _Float16 *m_s, const uint8_t *r_q6, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++, x_s += 32, m_s += 32, r_q6 += 26) {
        float16x8_t r0, r1, r2, r3;
        dequantQ6_32(r_q6, &r0, &r1, &r2, &r3);
        vst1q_f16((float16_t *)(x_s +  0), vaddq_f16(vld1q_f16((const float16_t *)(x_s +  0)), vaddq_f16(vld1q_f16((const float16_t *)(m_s +  0)), r0)));
        vst1q_f16((float16_t *)(x_s +  8), vaddq_f16(vld1q_f16((const float16_t *)(x_s +  8)), vaddq_f16(vld1q_f16((const float16_t *)(m_s +  8)), r1)));
        vst1q_f16((float16_t *)(x_s + 16), vaddq_f16(vld1q_f16((const float16_t *)(x_s + 16)), vaddq_f16(vld1q_f16((const float16_t *)(m_s + 16)), r2)));
        vst1q_f16((float16_t *)(x_s + 24), vaddq_f16(vld1q_f16((const float16_t *)(x_s + 24)), vaddq_f16(vld1q_f16((const float16_t *)(m_s + 24)), r3)));
    }
}

static inline void add3AndCopy512SliceQ6(_Float16 *x_s, const _Float16 *m_s, const uint8_t *r_q6,
                                         _Float16 *ax_s, int64_t xst, int n_ch) {
    if (xst == 512 && x_s == ax_s) {
        add3InPlace512SliceQ6(x_s, m_s, r_q6, (size_t)n_ch * 16u);
    } else if (xst == 512) {
        size_t nb = (size_t)n_ch * 16u;
        for (size_t b = 0; b < nb; b++, x_s += 32, m_s += 32, ax_s += 32, r_q6 += 26) {
            float16x8_t r0, r1, r2, r3;
            dequantQ6_32(r_q6, &r0, &r1, &r2, &r3);
            float16x8_t v0 = vaddq_f16(vld1q_f16((const float16_t *)(x_s +  0)), vaddq_f16(vld1q_f16((const float16_t *)(m_s +  0)), r0));
            float16x8_t v1 = vaddq_f16(vld1q_f16((const float16_t *)(x_s +  8)), vaddq_f16(vld1q_f16((const float16_t *)(m_s +  8)), r1));
            float16x8_t v2 = vaddq_f16(vld1q_f16((const float16_t *)(x_s + 16)), vaddq_f16(vld1q_f16((const float16_t *)(m_s + 16)), r2));
            float16x8_t v3 = vaddq_f16(vld1q_f16((const float16_t *)(x_s + 24)), vaddq_f16(vld1q_f16((const float16_t *)(m_s + 24)), r3));
            vst1q_f16((float16_t *)(x_s +  0), v0); vst1q_f16((float16_t *)(ax_s +  0), v0);
            vst1q_f16((float16_t *)(x_s +  8), v1); vst1q_f16((float16_t *)(ax_s +  8), v1);
            vst1q_f16((float16_t *)(x_s + 16), v2); vst1q_f16((float16_t *)(ax_s + 16), v2);
            vst1q_f16((float16_t *)(x_s + 24), v3); vst1q_f16((float16_t *)(ax_s + 24), v3);
        }
    } else {
        for (int c = 0; c < n_ch; c++) {
            float16_t *xp = (float16_t *)(x_s + (size_t)c * 512u);
            const float16_t *mp = (const float16_t *)(m_s + (size_t)c * 512u);
            float16_t *da = (float16_t *)(ax_s + (size_t)c * xst);
            const uint8_t *rp = r_q6 + (size_t)c * 16u * 26u;
            for (int b = 0; b < 16; b++, xp += 32, mp += 32, da += 32, rp += 26) {
                float16x8_t r0, r1, r2, r3;
                dequantQ6_32(rp, &r0, &r1, &r2, &r3);
                float16x8_t v0 = vaddq_f16(vld1q_f16(xp +  0), vaddq_f16(vld1q_f16(mp +  0), r0));
                float16x8_t v1 = vaddq_f16(vld1q_f16(xp +  8), vaddq_f16(vld1q_f16(mp +  8), r1));
                float16x8_t v2 = vaddq_f16(vld1q_f16(xp + 16), vaddq_f16(vld1q_f16(mp + 16), r2));
                float16x8_t v3 = vaddq_f16(vld1q_f16(xp + 24), vaddq_f16(vld1q_f16(mp + 24), r3));
                vst1q_f16(xp +  0, v0); vst1q_f16(da +  0, v0);
                vst1q_f16(xp +  8, v1); vst1q_f16(da +  8, v1);
                vst1q_f16(xp + 16, v2); vst1q_f16(da + 16, v2);
                vst1q_f16(xp + 24, v3); vst1q_f16(da + 24, v3);
            }
        }
    }
}

static inline void transpose8x8_u16(const uint16_t *r0, const uint16_t *r1, const uint16_t *r2, const uint16_t *r3,
                                    const uint16_t *r4, const uint16_t *r5, const uint16_t *r6, const uint16_t *r7,
                                    uint16_t *dst_col, size_t dst_stride) {
    uint16x8_t a0 = vld1q_u16(r0), a1 = vld1q_u16(r1), a2 = vld1q_u16(r2), a3 = vld1q_u16(r3);
    uint16x8_t a4 = vld1q_u16(r4), a5 = vld1q_u16(r5), a6 = vld1q_u16(r6), a7 = vld1q_u16(r7);
    uint16x8_t b0 = vtrn1q_u16(a0, a1), b1 = vtrn2q_u16(a0, a1);
    uint16x8_t b2 = vtrn1q_u16(a2, a3), b3 = vtrn2q_u16(a2, a3);
    uint16x8_t b4 = vtrn1q_u16(a4, a5), b5 = vtrn2q_u16(a4, a5);
    uint16x8_t b6 = vtrn1q_u16(a6, a7), b7 = vtrn2q_u16(a6, a7);
    uint32x4_t c0 = vtrn1q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b2));
    uint32x4_t c2 = vtrn2q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b2));
    uint32x4_t c1 = vtrn1q_u32(vreinterpretq_u32_u16(b1), vreinterpretq_u32_u16(b3));
    uint32x4_t c3 = vtrn2q_u32(vreinterpretq_u32_u16(b1), vreinterpretq_u32_u16(b3));
    uint32x4_t c4 = vtrn1q_u32(vreinterpretq_u32_u16(b4), vreinterpretq_u32_u16(b6));
    uint32x4_t c6 = vtrn2q_u32(vreinterpretq_u32_u16(b4), vreinterpretq_u32_u16(b6));
    uint32x4_t c5 = vtrn1q_u32(vreinterpretq_u32_u16(b5), vreinterpretq_u32_u16(b7));
    uint32x4_t c7 = vtrn2q_u32(vreinterpretq_u32_u16(b5), vreinterpretq_u32_u16(b7));
    uint64x2_t d0 = vtrn1q_u64(vreinterpretq_u64_u32(c0), vreinterpretq_u64_u32(c4));
    uint64x2_t d4 = vtrn2q_u64(vreinterpretq_u64_u32(c0), vreinterpretq_u64_u32(c4));
    uint64x2_t d1 = vtrn1q_u64(vreinterpretq_u64_u32(c1), vreinterpretq_u64_u32(c5));
    uint64x2_t d5 = vtrn2q_u64(vreinterpretq_u64_u32(c1), vreinterpretq_u64_u32(c5));
    uint64x2_t d2 = vtrn1q_u64(vreinterpretq_u64_u32(c2), vreinterpretq_u64_u32(c6));
    uint64x2_t d6 = vtrn2q_u64(vreinterpretq_u64_u32(c2), vreinterpretq_u64_u32(c6));
    uint64x2_t d3 = vtrn1q_u64(vreinterpretq_u64_u32(c3), vreinterpretq_u64_u32(c7));
    uint64x2_t d7 = vtrn2q_u64(vreinterpretq_u64_u32(c3), vreinterpretq_u64_u32(c7));
    vst1q_u16(dst_col + 0 * dst_stride, vreinterpretq_u16_u64(d0));
    vst1q_u16(dst_col + 1 * dst_stride, vreinterpretq_u16_u64(d1));
    vst1q_u16(dst_col + 2 * dst_stride, vreinterpretq_u16_u64(d2));
    vst1q_u16(dst_col + 3 * dst_stride, vreinterpretq_u16_u64(d3));
    vst1q_u16(dst_col + 4 * dst_stride, vreinterpretq_u16_u64(d4));
    vst1q_u16(dst_col + 5 * dst_stride, vreinterpretq_u16_u64(d5));
    vst1q_u16(dst_col + 6 * dst_stride, vreinterpretq_u16_u64(d6));
    vst1q_u16(dst_col + 7 * dst_stride, vreinterpretq_u16_u64(d7));
}

// Parallel NEON 8x8 transpose gather from mmap'd embed_tokens_fp16.npy [VOCAB, 5120] straight into zero-copy x512[0..np8-1]!
static void gatherEmbIdsToX512(const uint16_t *emb, const int32_t *ids, uint32_t nv_tot,
                               id<MTLBuffer> __strong *x512, int np8) {
    static const uint16_t s_zero_row[TP2_HID] = {0};
    uint16_t *dsts[8];
    for (int p = 0; p < np8; p++) dsts[p] = (uint16_t *)x512[p].contents;
    uint16_t * const *dst_arr = dsts;
    dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)np8, par_q, ^(size_t p) {
        uint32_t t_base = (uint32_t)(p * 512u);
        uint32_t nv_p = (t_base + 512u <= nv_tot) ? 512u : (nv_tot > t_base ? nv_tot - t_base : 0u);
        uint16_t *dst = dst_arr[p];
        for (uint32_t t0 = 0; t0 < 512u; t0 += 8u) {
            if (t0 >= nv_p) {
                uint16x8_t vz = vdupq_n_u16(0);
                for (uint32_t c = 0; c < TP2_HID; c++) vst1q_u16(dst + (size_t)c * 512u + t0, vz);
                continue;
            }
            const uint16_t *rows[8];
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t t = t0 + k;
                if (t < nv_p) {
                    int32_t tid = ids[t_base + t];
                    if ((uint32_t)tid >= (uint32_t)TP2_VOCAB) tid = 0;
                    rows[k] = emb + (size_t)(uint32_t)tid * TP2_HID;
                } else {
                    rows[k] = s_zero_row;
                }
            }
            for (uint32_t c0 = 0; c0 < TP2_HID; c0 += 8u) {
                transpose8x8_u16(rows[0] + c0, rows[1] + c0, rows[2] + c0, rows[3] + c0,
                                 rows[4] + c0, rows[5] + c0, rows[6] + c0, rows[7] + c0,
                                 dst + (size_t)c0 * 512u + t0, 512u);
            }
        }
    });
}

static inline void packAne512Slice(const _Float16 *ay_s, int64_t yst, const _Float16 *fg_s, _Float16 *dst_s, int n_ch) {
    if (!fg_s && yst == 512) {
        memcpy(dst_s, ay_s, (size_t)n_ch * 512u * 2u);
    } else if (!fg_s) {
        for (int c = 0; c < n_ch; c++) {
            memcpy(dst_s + (size_t)c * 512u, ay_s + (size_t)c * yst, 512u * 2u);
        }
    } else {
        for (int c = 0; c < n_ch; c++) {
            const float16_t *sy = (const float16_t *)(ay_s + (size_t)c * yst);
            const float16_t *sg = (const float16_t *)(fg_s + (size_t)c * 512u);
            float16_t *d = (float16_t *)(dst_s + (size_t)c * 512u);
            for (int t = 0; t < 512; t += 8) vst1q_f16(d + t, vaddq_f16(vld1q_f16(sy + t), vld1q_f16(sg + t)));
        }
    }
}

static inline void unpackFromANE(const _Float16 *src_ane, int64_t sc, _Float16 *dst, int T) {
    if (sc == T) { memcpy(dst, src_ane, (size_t)TP2_HID * (size_t)T * 2u); return; }
    for (int c = 0; c < TP2_HID; c++) {
        const float16_t *s = (const float16_t *)(src_ane + (size_t)c * sc);
        float16_t *d = (float16_t *)(dst + (size_t)c * T);
        for (int t = 0; t < T; t += 8) vst1q_f16(d + t, vld1q_f16(s + t));
    }
}

static inline void sumCompactAndGpuFFN(const _Float16 *y_ane, const _Float16 *y_gpu, _Float16 *dst, int T) {
    size_t n = (size_t)TP2_HID * T;
    for (size_t i = 0; i < n; i += 8) {
        vst1q_f16((float16_t *)(dst + i),
                  vaddq_f16(vld1q_f16((const float16_t *)(y_ane + i)),
                            vld1q_f16((const float16_t *)(y_gpu + i))));
    }
}

// Capture post-FFN residual x[HID, T_stride] rows [0..nv-1] into taps_base[t, tap_idx, c] (row-major [nv, 5, HID] fp16)
static inline void captureTapNV(const uint16_t *x_ht, uint16_t *taps_base, int tap_idx, int nv, int T_stride) {
    for (int t = 0; t < nv; t++) {
        uint16_t *dst = taps_base + ((size_t)t * TP2_NTAPS + tap_idx) * TP2_HID;
        for (int c = 0; c < TP2_HID; c++) dst[c] = x_ht[(size_t)c * T_stride + t];
    }
}
static inline void captureTap(const uint16_t *x_ht, uint16_t *taps_base, int tap_idx, int T) {
    captureTapNV(x_ht, taps_base, tap_idx, T, T);
}

// ---- Metal Buffers & Layer Structures ------------------------------------------------------------------------------
// File-backed zero-copy mmap(PROT_READ, MAP_PRIVATE) for weights >= 1 page (16 KB): keeps ~3.69 GiB of GPU weights
// as clean file-backed pages (0 anonymous phys_footprint, 0 swap/compression while idle, instant load!).
static id<MTLBuffer> loadBuf(id<MTLDevice> dev, NSString *path, size_t *outBytes) {
    const char *cp = path.UTF8String;
    int fd = open(cp, O_RDONLY);
    if (fd < 0) die("missing %s: %s", cp, strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); die("stat %s failed", cp); }
    size_t sz = (size_t)st.st_size;
    if (outBytes) *outBytes = sz;
    size_t ps = (size_t)getpagesize();
    if (sz >= ps) {
        size_t al = (sz + ps - 1) & ~(ps - 1);
        void *ptr = mmap(NULL, al, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (ptr == MAP_FAILED) die("mmap %s (%zu B): %s", cp, al, strerror(errno));
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:ptr length:al options:MTLResourceStorageModeShared
                                            deallocator:^(void *p, NSUInteger len) { munmap(p, len); }];
        if (!b) { munmap(ptr, al); die("newBufferWithBytesNoCopy %s (%zu B) failed", cp, al); }
        return b;
    }
    void *tmp = malloc(sz);
    if (!tmp) { close(fd); die("malloc %zu failed", sz); }
    ssize_t rd = read(fd, tmp, sz);
    close(fd);
    if (rd != (ssize_t)sz) { free(tmp); die("read %s failed", cp); }
    id<MTLBuffer> b = [dev newBufferWithBytes:tmp length:sz options:MTLResourceStorageModeShared];
    free(tmp);
    if (!b) die("alloc buf %s failed", cp);
    return b;
}
static id<MTLBuffer> allocBuf(id<MTLDevice> dev, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n > 0 ? n : 64 options:MTLResourceStorageModeShared];
    if (!b) die("allocBuf %zu failed", n);
    memset(b.contents, 0, b.length);
    return b;
}

typedef struct { id<MTLBuffer> idx, lut, sc, lra, lrb; uint32_t O, K, R_LR, is_scalar, is_tiled32; } VQProj;
typedef struct { id<MTLBuffer> w8, sc, lra, lrb; uint32_t O, K, R_LR; } I8Proj;

typedef struct {
    int is_attn;
    uint32_t F_gpu;
    id<MTLBuffer> ln1, ln2, rot_in, rot_out, rot_mlp_in, rot_mlp_mid_gpu;
    VQProj qkv, z, out;
    id<MTLBuffer> ab, cw, dt, nega, nw, CS, S;
    id<MTLBuffer> pend_qkv, pend_kh, pend_dec, pend_U;
    VQProj q, o;
    I8Proj k, v;
    id<MTLBuffer> qn, kn, K8, KS, V8, VS, Vf;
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

static void buildTreePrm(TreeGDNPrm *tp, AttnPrm *ap, const int32_t *parent, const uint32_t *commit_path, int commit_len, int T) {
    memset(tp, 0, sizeof *tp);
    memset(ap, 0, sizeof *ap);
    ap->tree_mode = 1;
    for (int t = 0; t < T; t++) {
        tp->parent[t] = parent[t];
        int path[16], plen = 0, cur = t;
        uint32_t mask = 0;
        while (cur >= 0 && plen < 16) { mask |= (1u << cur); path[plen++] = cur; cur = parent[cur]; }
        ap->anc[t] = mask;
        int seq[20], slen = 0;
        seq[slen++] = 0; seq[slen++] = 1; seq[slen++] = 2;
        for (int k = plen - 1; k >= 0; k--) seq[slen++] = 3 + path[k];
        for (int j = 0; j < 4; j++) tp->tap[t * 4 + j] = (uint32_t)seq[slen - 4 + j];
    }
    tp->commit_len = (uint32_t)commit_len;
    for (int m = 0; m < commit_len && m < 16; m++) tp->commit_path[m] = commit_path[m];
}

static void fillRoPEForDepths(float *cs, uint32_t p0, const int32_t *depths, int T) {
    static double inv32[32];
    static int inv_init = 0;
    if (!inv_init) {
        for (int j = 0; j < 32; j++) inv32[j] = 1.0 / pow(10000000.0, (double)(2 * j) / 64.0);
        inv_init = 1;
    }
    for (int t = 0; t < T; t++) {
        double pos = (double)(p0 + (uint32_t)depths[t]);
        for (int j = 0; j < 32; j++) {
            double ang = pos * inv32[j];
            float c = (float)cos(ang), s = (float)sin(ang);
            cs[(t * 64 + j) * 2] = c; cs[(t * 64 + j) * 2 + 1] = s;
            cs[(t * 64 + 32 + j) * 2] = c; cs[(t * 64 + 32 + j) * 2 + 1] = s;
        }
    }
}

static void gatherEmbIdsToXDec(const uint16_t *emb, const uint32_t *ids, int T, uint16_t *dst) {
    const uint16_t *rows[32];
    if (T > 32) T = 32;
    for (int t = 0; t < T; t++) {
        uint32_t tid = ids[t];
        if (tid >= (uint32_t)TP2_VOCAB) tid = 0;
        rows[t] = emb + (size_t)tid * TP2_HID;
    }
    for (int c = 0; c < TP2_HID; c++) {
        uint16_t *d = dst + (size_t)c * (size_t)T;
        for (int t = 0; t < T; t++) d[t] = rows[t][c];
    }
}

static void loadVQ2x16PreTiled(id<MTLDevice> dev, NSString *d, NSString *pfx, uint32_t O, uint32_t K, VQProj *p) {
    p->O = O; p->K = K; p->is_tiled32 = 0;
    NSString *lut4P32 = [d stringByAppendingFormat:@"/%@.lut4t32", pfx];
    NSString *lut4P   = [d stringByAppendingFormat:@"/%@.lut4t", pfx];
    if ([[NSFileManager defaultManager] fileExistsAtPath:lut4P32]) {
        p->is_scalar = 1;
        p->is_tiled32 = 1;
        p->idx = loadBuf(dev, lut4P32, NULL);
    } else if ([[NSFileManager defaultManager] fileExistsAtPath:lut4P]) {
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
static void loadVQ2x64PreTiled(id<MTLDevice> dev, NSString *d, NSString *pfx, uint32_t O, uint32_t K, id<MTLBuffer> dummy, VQProj *p, int allow_32) {
    p->O = O; p->K = K; p->is_tiled32 = 0;
    NSString *p32 = [d stringByAppendingFormat:@"/%@.idx6t32", pfx];
    if (allow_32 && [[NSFileManager defaultManager] fileExistsAtPath:p32]) {
        p->idx = loadBuf(dev, p32, NULL);
        p->is_tiled32 = 1;
    } else {
        p->idx = loadBuf(dev, [d stringByAppendingFormat:@"/%@.idx6t", pfx], NULL);
    }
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

typedef struct {
    int rank;
    int T;
    int n_layers;       // default 64; --layers N (8, 16, ..., 64) for fast 1-chunk go/no-go!
    int n_chunks;       // n_layers / 8
    int has_decode;     // 1 if ffn_L0_T{T} exists (0 on prefill-only --entries pf64 test packages)
    int has_dyn_t8;     // 1 if T==16 AND ffn_L0_T8 + head_T8 also loaded for dynamic per-cycle T=8/T=16!
    int pure_gpu_ffn;   // 1 if F_gpu == rank_half (8K R0 / 9K R1): 0K ANE FFN during decode!
    int last_T;         // T_run used by last runVerify64 (for matching commitRank64!)
    const uint16_t *emb_fp16; // mmap'd embed_tokens_fp16.npy [VOCAB, 5120] fp16 (zero-copy token-ID prefill!)
    void *emb_mmap;
    size_t emb_mmap_len;
    int has_pf64;
    int has_pf64_custom;// 1 if custom prefill-only ffn_pf_L*_T64 or ffn2_pf_L*_T64 or ffn4_pf_L*_T64 exists
    int has_pf64_2;     // 1 if 2-block Ffn2 entry ffn2_pf_L*_T64 (xa, xb -> ya, yb) exists (V8 pair mode!)
    int has_pf64_4;     // 1 if 4-block Ffn4 entry ffn4_pf_L*_T64 (x0..x3 -> y0..y3) exists (256-tok quad mode!)
    int has_pf64_8;     // 1 if 8-block 1-IO Ffn8 entry ffn8_pf_L*_T64 (x[512] -> y[512]) exists (512-tok octad mode!)
    uint32_t pf_ane_gdn, pf_gpu_gdn;   // GDN-layer prefill ANE/GPU FFN split
    uint32_t pf_ane_attn, pf_gpu_attn; // Attn-layer prefill ANE/GPU FFN split (e.g. 0K GPU FFN on Attn!)
    uint32_t pf_ane_ch[TP2_NLAYERS];
    uint32_t pf_gpu_ch[TP2_NLAYERS];
    uint32_t Lmax;
    LayerGPU L[TP2_NLAYERS];
    void *ane_models[TP2_NCHUNKS];
    void *ane_fn[TP2_NLAYERS], *ane_x[TP2_NLAYERS], *ane_y[TP2_NLAYERS], *ane_bind[TP2_NLAYERS];
    int64_t ane_xst[TP2_NLAYERS], ane_yst[TP2_NLAYERS];
    // Dynamic T=8 bindings (loaded alongside T=16 when --T 16 and ffn_L0_T8 exists)
    void *ane_fn8[TP2_NLAYERS], *ane_x8[TP2_NLAYERS], *ane_y8[TP2_NLAYERS], *ane_bind8[TP2_NLAYERS];
    int64_t ane_xst8[TP2_NLAYERS], ane_yst8[TP2_NLAYERS];
    // Standard 4K/5K T=64 ANE FFN bindings (auto-detected if ffn_L0_T64 exists in chunk 0)
    void *ane_fn64[TP2_NLAYERS], *ane_x64[TP2_NLAYERS], *ane_y64[TP2_NLAYERS], *ane_bind64[TP2_NLAYERS];
    int64_t ane_xst64[TP2_NLAYERS], ane_yst64[TP2_NLAYERS];
    // Custom prefill-only T=64 ANE FFN bindings (shared 1x IO buffer across all layers -> 1.28 MB total!)
    void *ane_fn64f[TP2_NLAYERS], *ane_bind64f[TP2_NLAYERS];
    void *ane_x64f, *ane_y64f;
    int64_t ane_xst64f, ane_yst64f;
    // 2-block Ffn2 prefill bindings ffn2_pf_L*_T64 (xa, xb -> ya, yb; 6 dedicated IO slots = 15.36 MB -> 0 ANE gap & deep cross-layer ring!)
    void *ane_fn64_2[TP2_NLAYERS], *ane_bind64_2[6][TP2_NLAYERS];
    void *ane_xa64_2[6], *ane_xb64_2[6], *ane_ya64_2[6], *ane_yb64_2[6];
    int64_t ane_xst64_2, ane_yst64_2;
    // 4-block Ffn4 prefill bindings ffn4_pf_L*_T64 (x0..x3 -> y0..y3; 4 dedicated IO slots = 20.48 MB -> 1024-tok pipeline!)
    void *ane_fn64_4[TP2_NLAYERS], *ane_bind64_4[4][TP2_NLAYERS];
    void *ane_x64_4[4][4], *ane_y64_4[4][4];
    int64_t ane_xst64_4, ane_yst64_4;
    // 8-block 1-IO Ffn8 prefill bindings ffn8_pf_L*_T64 (x[512] -> y[512]; 8 dedicated IO slots = 81.92 MB -> 4096-tok zero-pack D=4 pipeline!)
    void *ane_fn64_8[TP2_NLAYERS], *ane_bind64_8[8][TP2_NLAYERS];
    void *ane_x64_8[8], *ane_y64_8[8];
    int64_t ane_xst64_8, ane_yst64_8;
    void *head_model, *head_fn, *head_x, *head_y, *head_bind;
    int64_t head_xst, head_yst;
    void *head_fn8, *head_x8, *head_y8, *head_bind8;
    int64_t head_xst8, head_yst8;
} Rank64;

static inline void *pf64Bind(const Rank64 *R, int i) { return R->has_pf64_custom ? R->ane_bind64f[i] : R->ane_bind64[i]; }
static inline void *pf64XBuf(const Rank64 *R, int i) { return R->has_pf64_custom ? R->ane_x64f : R->ane_x64[i]; }
static inline void *pf64YBuf(const Rank64 *R, int i) { return R->has_pf64_custom ? R->ane_y64f : R->ane_y64[i]; }
static inline int64_t pf64Xst(const Rank64 *R, int i) { return R->has_pf64_custom ? R->ane_xst64f : R->ane_xst64[i]; }
static inline int64_t pf64Yst(const Rank64 *R, int i) { return R->has_pf64_custom ? R->ane_yst64f : R->ane_yst64[i]; }

static int readJsonIntKey(NSString *path, NSString *key, int fallback) {
    NSData *d = [NSData dataWithContentsOfFile:path];
    if (!d) return fallback;
    id obj = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
    if ([obj isKindOfClass:[NSDictionary class]] && obj[key]) return [obj[key] intValue];
    return fallback;
}

static void loadRank64(id<MTLDevice> dev, NSString *rankDir, int rank, int T, int n_layers, uint32_t Lmax,
                       int allow_pf64, id<MTLBuffer> dummy, Rank64 *R) {
    memset((void *)R, 0, sizeof *R);
    if (n_layers <= 0 || n_layers > TP2_NLAYERS || (n_layers % 8) != 0) die("--layers %d must be 8,16,...,64", n_layers);
    R->rank = rank; R->T = T; R->Lmax = Lmax;
    R->n_layers = n_layers; R->n_chunks = n_layers / 8;
    double t0 = now_us();
    int allow_custom_pf = (!getenv("TP2_FULL_ANE_PF") || atoi(getenv("TP2_FULL_ANE_PF")) != 0);
    uint32_t rank_half = (rank == 0) ? 8192u : 9216u;

    char err[2048] = {0};
    for (int c = 0; c < R->n_chunks; c++) {
        int l0 = c * 8, l1 = l0 + 7;
        NSString *pkg = (rank == 0)
            ? [rankDir stringByAppendingFormat:@"/ane/tp0_ffn4k_L%02d-%02d.aimodel", l0, l1]
            : [rankDir stringByAppendingFormat:@"/ane/tp1_ffn5k_L%02d-%02d.aimodel", l0, l1];
        R->ane_models[c] = CAI.model_load(pkg.UTF8String, 0, 1, err, sizeof err);
        if (!R->ane_models[c]) die("CAI load chunk %s: %s", pkg.UTF8String, err);
        if (c == 0) {
            if (allow_pf64) {
                char perr[512] = {0};
                void *probe = CAI.func_load(R->ane_models[0], "ffn_L0_T64", perr, sizeof perr);
                if (probe) {
                    R->has_pf64 = 1;
                    R->ane_fn64[0] = probe;
                }
                if (allow_custom_pf) {
                    char ferr[512] = {0};
                    void *pf64f = CAI.func_load(R->ane_models[0], "ffn_pf_L0_T64", ferr, sizeof ferr);
                    if (pf64f) {
                        R->has_pf64_custom = 1;
                        R->has_pf64 = 1;
                        R->ane_fn64f[0] = pf64f;
                    }
                    char f2err[512] = {0};
                    void *pf64_2 = CAI.func_load(R->ane_models[0], "ffn2_pf_L0_T64", f2err, sizeof f2err);
                    if (pf64_2) {
                        R->has_pf64_2 = 1;
                        R->has_pf64_custom = 1;
                        R->has_pf64 = 1;
                        R->ane_fn64_2[0] = pf64_2;
                    }
                    char f4err[512] = {0};
                    void *pf64_4 = CAI.func_load(R->ane_models[0], "ffn4_pf_L0_T64", f4err, sizeof f4err);
                    if (pf64_4) {
                        R->has_pf64_4 = 1;
                        R->has_pf64_custom = 1;
                        R->has_pf64 = 1;
                        R->ane_fn64_4[0] = pf64_4;
                    }
                    char f8err[512] = {0};
                    void *pf64_8 = CAI.func_load(R->ane_models[0], "ffn8_pf_L0_T64", f8err, sizeof f8err);
                    if (pf64_8) {
                        R->has_pf64_8 = 1;
                        R->has_pf64_custom = 1;
                        R->has_pf64 = 1;
                        R->ane_fn64_8[0] = pf64_8;
                    }
                    if (!R->has_pf64) {
                        fprintf(stderr, "tp2_worker: chunk 0 pf probe failed: pf64='%s' pf64_8='%s'\n", ferr, f8err);
                    }
                }
            }
            char d8err[512] = {0};
            void *dp8 = CAI.func_load(R->ane_models[0], "ffn_L0_T8", d8err, sizeof d8err);
            char derr[512] = {0};
            char dfn[64]; snprintf(dfn, sizeof dfn, "ffn_L0_T%d", T);
            if (T == 8) {
                if (dp8) { R->has_decode = 1; R->ane_fn[0] = dp8; }
                else fprintf(stderr, "tp2_worker: chunk 0 ffn_L0_T8 failed: '%s'\n", d8err);
            } else {
                void *dp = CAI.func_load(R->ane_models[0], dfn, derr, sizeof derr);
                if (dp) {
                    R->has_decode = 1; R->ane_fn[0] = dp;
                    if (dp8) { R->has_dyn_t8 = 1; R->ane_fn8[0] = dp8; }
                } else if (dp8) {
                    fprintf(stderr, "tp2_worker: WARNING %s failed ('%s') -> falling back to T=8\n", dfn, derr);
                    T = 8; R->T = 8;
                    R->has_decode = 1; R->ane_fn[0] = dp8;
                } else {
                    fprintf(stderr, "tp2_worker: chunk 0 %s='%s' ffn_L0_T8='%s'\n", dfn, derr, d8err);
                }
            }
            if (!R->has_decode && !R->has_pf64) die("chunk 0 has neither %s nor prefill T64 entry (derr=%s d8err=%s)", dfn, derr, d8err);
        }
        for (int i = l0; i <= l1; i++) {
            if (R->has_decode) {
                if (!R->ane_fn[i]) {
                    char fnm[64]; snprintf(fnm, sizeof fnm, "ffn_L%d_T%d", i, T);
                    R->ane_fn[i] = CAI.func_load(R->ane_models[c], fnm, err, sizeof err);
                    if (!R->ane_fn[i]) die("func %s: %s", fnm, err);
                }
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
            if (R->has_dyn_t8) {
                if (!R->ane_fn8[i]) {
                    char fnm8[64]; snprintf(fnm8, sizeof fnm8, "ffn_L%d_T8", i);
                    R->ane_fn8[i] = CAI.func_load(R->ane_models[c], fnm8, err, sizeof err);
                    if (!R->ane_fn8[i]) die("func %s: %s", fnm8, err);
                }
                int64_t xsh8d[4], xst8d[4], ysh8d[4], yst8d[4]; int xrk8d = 0, yrk8d = 0;
                char in8d[64], out8d[64];
                describeIOJson(R->ane_fn8[i], xsh8d, xst8d, &xrk8d, ysh8d, yst8d, &yrk8d, in8d, out8d);
                R->ane_xst8[i] = xst8d[1]; R->ane_yst8[i] = yst8d[1];
                R->ane_x8[i] = CAI.buf_create(0, xrk8d, xsh8d, xst8d, err, sizeof err);
                R->ane_y8[i] = CAI.buf_create(0, yrk8d, ysh8d, yst8d, err, sizeof err);
                const char *xn8d[] = {in8d}, *yn8d[] = {out8d};
                void *xb8d[] = {R->ane_x8[i]}, *yb8d[] = {R->ane_y8[i]};
                R->ane_bind8[i] = CAI.bind_create(R->ane_fn8[i], 1, xn8d, xb8d, 1, yn8d, yb8d, 0, NULL, NULL, err, sizeof err);
            }
            if (R->has_pf64 && !R->has_pf64_custom) {
                if (!R->ane_fn64[i]) {
                    char fnm64[64]; snprintf(fnm64, sizeof fnm64, "ffn_L%d_T64", i);
                    R->ane_fn64[i] = CAI.func_load(R->ane_models[c], fnm64, err, sizeof err);
                    if (!R->ane_fn64[i]) die("func %s: %s", fnm64, err);
                }
                int64_t xsh6[4], xst6[4], ysh6[4], yst6[4]; int xrk6 = 0, yrk6 = 0;
                char in6[64], out6[64];
                describeIOJson(R->ane_fn64[i], xsh6, xst6, &xrk6, ysh6, yst6, &yrk6, in6, out6);
                R->ane_xst64[i] = xst6[1]; R->ane_yst64[i] = yst6[1];
                R->ane_x64[i] = CAI.buf_create(0, xrk6, xsh6, xst6, err, sizeof err);
                R->ane_y64[i] = CAI.buf_create(0, yrk6, ysh6, yst6, err, sizeof err);
                const char *xn6[] = {in6}, *yn6[] = {out6};
                void *xb6[] = {R->ane_x64[i]}, *yb6[] = {R->ane_y64[i]};
                R->ane_bind64[i] = CAI.bind_create(R->ane_fn64[i], 1, xn6, xb6, 1, yn6, yb6, 0, NULL, NULL, err, sizeof err);
            }
            if (R->has_pf64_custom && R->ane_fn64f[0]) {
                if (!R->ane_fn64f[i]) {
                    char f64f[64]; snprintf(f64f, sizeof f64f, "ffn_pf_L%d_T64", i);
                    R->ane_fn64f[i] = CAI.func_load(R->ane_models[c], f64f, err, sizeof err);
                    if (!R->ane_fn64f[i]) die("func %s: %s", f64f, err);
                }
                int64_t xshf[4], xstf[4], yshf[4], ystf[4]; int xrkf = 0, yrkf = 0;
                char inf[64], outf[64];
                describeIOJson(R->ane_fn64f[i], xshf, xstf, &xrkf, yshf, ystf, &yrkf, inf, outf);
                if (!R->ane_x64f) {
                    R->ane_xst64f = xstf[1]; R->ane_yst64f = ystf[1];
                    R->ane_x64f = CAI.buf_create(0, xrkf, xshf, xstf, err, sizeof err);
                    R->ane_y64f = CAI.buf_create(0, yrkf, yshf, ystf, err, sizeof err);
                } else if (xstf[1] != R->ane_xst64f || ystf[1] != R->ane_yst64f) {
                    die("ffn_pf_L%d_T64 stride mismatch", i);
                }
                const char *xnf[] = {inf}, *ynf[] = {outf};
                void *xbf[] = {R->ane_x64f}, *ybf[] = {R->ane_y64f};
                R->ane_bind64f[i] = CAI.bind_create(R->ane_fn64f[i], 1, xnf, xbf, 1, ynf, ybf, 0, NULL, NULL, err, sizeof err);
            }
            if (R->has_pf64_2) {
                if (!R->ane_fn64_2[i]) {
                    char f2[64]; snprintf(f2, sizeof f2, "ffn2_pf_L%d_T64", i);
                    R->ane_fn64_2[i] = CAI.func_load(R->ane_models[c], f2, err, sizeof err);
                    if (!R->ane_fn64_2[i]) die("func %s: %s", f2, err);
                }
                int64_t xsh2[4], xst2[4], ysh2[4], yst2[4]; int xrk2 = 0, yrk2 = 0;
                char in2[64], out2[64];
                describeIOJson(R->ane_fn64_2[i], xsh2, xst2, &xrk2, ysh2, yst2, &yrk2, in2, out2);
                if (!R->ane_xa64_2[0]) {
                    R->ane_xst64_2 = xst2[1]; R->ane_yst64_2 = yst2[1];
                    for (int sl = 0; sl < 6; sl++) {
                        R->ane_xa64_2[sl] = CAI.buf_create(0, xrk2, xsh2, xst2, err, sizeof err);
                        R->ane_xb64_2[sl] = CAI.buf_create(0, xrk2, xsh2, xst2, err, sizeof err);
                        R->ane_ya64_2[sl] = CAI.buf_create(0, yrk2, ysh2, yst2, err, sizeof err);
                        R->ane_yb64_2[sl] = CAI.buf_create(0, yrk2, ysh2, yst2, err, sizeof err);
                    }
                } else if (xst2[1] != R->ane_xst64_2 || yst2[1] != R->ane_yst64_2) {
                    die("ffn2_pf_L%d_T64 stride mismatch", i);
                }
                const char *xn2[] = {"xa", "xb"}, *yn2[] = {"ya", "yb"};
                for (int sl = 0; sl < 6; sl++) {
                    void *xb2[] = {R->ane_xa64_2[sl], R->ane_xb64_2[sl]}, *yb2[] = {R->ane_ya64_2[sl], R->ane_yb64_2[sl]};
                    R->ane_bind64_2[sl][i] = CAI.bind_create(R->ane_fn64_2[i], 2, xn2, xb2, 2, yn2, yb2, 0, NULL, NULL, err, sizeof err);
                    if (!R->ane_bind64_2[sl][i]) die("bind ffn2_pf_L%d_T64 sl=%d: %s", i, sl, err);
                }
            }
            if (R->has_pf64_4) {
                if (!R->ane_fn64_4[i]) {
                    char f4[64]; snprintf(f4, sizeof f4, "ffn4_pf_L%d_T64", i);
                    R->ane_fn64_4[i] = CAI.func_load(R->ane_models[c], f4, err, sizeof err);
                    if (!R->ane_fn64_4[i]) die("func %s: %s", f4, err);
                }
                int64_t xsh4[4], xst4[4], ysh4[4], yst4[4]; int xrk4 = 0, yrk4 = 0;
                char in4[64], out4[64];
                describeIOJson(R->ane_fn64_4[i], xsh4, xst4, &xrk4, ysh4, yst4, &yrk4, in4, out4);
                if (!R->ane_x64_4[0][0]) {
                    R->ane_xst64_4 = xst4[1]; R->ane_yst64_4 = yst4[1];
                    for (int sl = 0; sl < 4; sl++) {
                        for (int q = 0; q < 4; q++) {
                            R->ane_x64_4[sl][q] = CAI.buf_create(0, xrk4, xsh4, xst4, err, sizeof err);
                            R->ane_y64_4[sl][q] = CAI.buf_create(0, yrk4, ysh4, yst4, err, sizeof err);
                        }
                    }
                } else if (xst4[1] != R->ane_xst64_4 || yst4[1] != R->ane_yst64_4) {
                    die("ffn4_pf_L%d_T64 stride mismatch", i);
                }
                const char *xn4[] = {"x0", "x1", "x2", "x3"}, *yn4[] = {"y0", "y1", "y2", "y3"};
                for (int sl = 0; sl < 4; sl++) {
                    void *xb4[] = {R->ane_x64_4[sl][0], R->ane_x64_4[sl][1], R->ane_x64_4[sl][2], R->ane_x64_4[sl][3]};
                    void *yb4[] = {R->ane_y64_4[sl][0], R->ane_y64_4[sl][1], R->ane_y64_4[sl][2], R->ane_y64_4[sl][3]};
                    R->ane_bind64_4[sl][i] = CAI.bind_create(R->ane_fn64_4[i], 4, xn4, xb4, 4, yn4, yb4, 0, NULL, NULL, err, sizeof err);
                    if (!R->ane_bind64_4[sl][i]) die("bind ffn4_pf_L%d_T64 sl=%d: %s", i, sl, err);
                }
            }
            if (R->has_pf64_8) {
                if (!R->ane_fn64_8[i]) {
                    char f8[64]; snprintf(f8, sizeof f8, "ffn8_pf_L%d_T64", i);
                    R->ane_fn64_8[i] = CAI.func_load(R->ane_models[c], f8, err, sizeof err);
                    if (!R->ane_fn64_8[i]) die("func %s: %s", f8, err);
                }
                int64_t xsh8[4], xst8[4], ysh8[4], yst8[4]; int xrk8 = 0, yrk8 = 0;
                char in8[64], out8[64];
                describeIOJson(R->ane_fn64_8[i], xsh8, xst8, &xrk8, ysh8, yst8, &yrk8, in8, out8);
                if (!R->ane_x64_8[0]) {
                    R->ane_xst64_8 = xst8[1]; R->ane_yst64_8 = yst8[1];
                    for (int sl = 0; sl < 8; sl++) {
                        R->ane_x64_8[sl] = CAI.buf_create(0, xrk8, xsh8, xst8, err, sizeof err);
                        R->ane_y64_8[sl] = CAI.buf_create(0, yrk8, ysh8, yst8, err, sizeof err);
                    }
                } else if (xst8[1] != R->ane_xst64_8 || yst8[1] != R->ane_yst64_8) {
                    die("ffn8_pf_L%d_T64 stride mismatch", i);
                }
                const char *xn8[] = {in8}, *yn8[] = {out8};
                for (int sl = 0; sl < 8; sl++) {
                    void *xb8[] = {R->ane_x64_8[sl]}, *yb8[] = {R->ane_y64_8[sl]};
                    R->ane_bind64_8[sl][i] = CAI.bind_create(R->ane_fn64_8[i], 1, xn8, xb8, 1, yn8, yb8, 0, NULL, NULL, err, sizeof err);
                    if (!R->ane_bind64_8[sl][i]) die("bind ffn8_pf_L%d_T64 sl=%d: %s", i, sl, err);
                }
            }
        }
    }

    // Resolve per-layer prefill ANE/GPU FFN split (GDN vs Attn; auto from chunk_0.json / manifest.json)
    if (R->has_pf64_custom) {
        int ch_gdn = readJsonIntKey([rankDir stringByAppendingPathComponent:@"chunk_0.json"], @"pf_ane_ch", -1);
        if (ch_gdn < 0) ch_gdn = readJsonIntKey([rankDir stringByAppendingPathComponent:@"manifest.json"], @"pf_ane_ch", (int)rank_half);
        int ch_att = readJsonIntKey([rankDir stringByAppendingPathComponent:@"chunk_0.json"], @"pf_ane_ch_attn", -1);
        if (ch_att < 0) ch_att = readJsonIntKey([rankDir stringByAppendingPathComponent:@"manifest.json"], @"pf_ane_ch_attn", ch_gdn);
        const char *env_ch = getenv("TP2_PF_ANE_CH");
        if (env_ch && atoi(env_ch) > 0) ch_gdn = ch_att = atoi(env_ch);
        if (ch_gdn < 0 || (uint32_t)ch_gdn > rank_half || (ch_gdn % 1024) != 0) die("invalid pf_ane_ch=%d", ch_gdn);
        if (ch_att < 0 || (uint32_t)ch_att > rank_half || (ch_att % 1024) != 0) die("invalid pf_ane_ch_attn=%d", ch_att);
        R->pf_ane_gdn = (uint32_t)ch_gdn; R->pf_gpu_gdn = rank_half - R->pf_ane_gdn;
        R->pf_ane_attn = (uint32_t)ch_att; R->pf_gpu_attn = rank_half - R->pf_ane_attn;
    } else {
        R->pf_ane_gdn = R->pf_ane_attn = (rank == 0) ? 4096u : 5120u;
        R->pf_gpu_gdn = R->pf_gpu_attn = 4096u;
    }
    for (int i = 0; i < TP2_NLAYERS; i++) {
        int is_a = (i % 4 == 3);
        R->pf_ane_ch[i] = is_a ? R->pf_ane_attn : R->pf_ane_gdn;
        R->pf_gpu_ch[i] = is_a ? R->pf_gpu_attn : R->pf_gpu_gdn;
    }

    NSString *hpkg = [rankDir stringByAppendingFormat:@"/ane/head_tp%d_half.aimodel", rank];
    struct stat hst;
    if (stat(hpkg.UTF8String, &hst) == 0) {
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
        if (R->has_dyn_t8) {
            char h8err[512] = {0};
            R->head_fn8 = CAI.func_load(R->head_model, "head_T8", h8err, sizeof h8err);
            if (R->head_fn8) {
                int64_t hxsh8[4], hxst8[4], hysh8[4], hyst8[4]; int hxrk8 = 0, hyrk8 = 0;
                char hin8[64], hout8[64];
                describeIOJson(R->head_fn8, hxsh8, hxst8, &hxrk8, hysh8, hyst8, &hyrk8, hin8, hout8);
                R->head_xst8 = hxst8[1]; R->head_yst8 = hyst8[0];
                R->head_x8 = CAI.buf_create(0, hxrk8, hxsh8, hxst8, err, sizeof err);
                R->head_y8 = CAI.buf_create(0, hyrk8, hysh8, hyst8, err, sizeof err);
                const char *hxn8[] = {hin8}, *hyn8[] = {hout8};
                void *hxb8[] = {R->head_x8}, *hyb8[] = {R->head_y8};
                R->head_bind8 = CAI.bind_create(R->head_fn8, 1, hxn8, hxb8, 1, hyn8, hyb8, 0, NULL, NULL, err, sizeof err);
            } else {
                R->has_dyn_t8 = 0;
            }
        }
    } else if (R->has_decode) {
        die("missing head %s", hpkg.UTF8String);
    }

    // Optional mmap of embed_tokens_fp16.npy [248320, 5120] fp16 for zero-copy token-ID prefill (skips 330 MB TCP!)
    {
        NSString *epkg = [rankDir stringByAppendingPathComponent:@"embed_tokens_fp16.npy"];
        int efd = open(epkg.UTF8String, O_RDONLY);
        if (efd >= 0) {
            struct stat est;
            if (fstat(efd, &est) == 0 && est.st_size > 128) {
                void *em = mmap(NULL, (size_t)est.st_size, PROT_READ, MAP_PRIVATE, efd, 0);
                if (em != MAP_FAILED) {
                    const uint8_t *p = (const uint8_t *)em;
                    size_t hdr_len = 0;
                    if (memcmp(p, "\x93NUMPY", 6) == 0) {
                        if (p[6] == 1) hdr_len = 10u + (size_t)(p[8] | ((uint32_t)p[9] << 8));
                        else if (p[6] >= 2) hdr_len = 12u + (size_t)(p[8] | ((uint32_t)p[9] << 8) | ((uint32_t)p[10] << 16) | ((uint32_t)p[11] << 24));
                    }
                    size_t need = hdr_len + (size_t)TP2_VOCAB * (size_t)TP2_HID * 2u;
                    if (hdr_len > 0 && (size_t)est.st_size >= need) {
                        R->emb_mmap = em;
                        R->emb_mmap_len = (size_t)est.st_size;
                        R->emb_fp16 = (const uint16_t *)(p + hdr_len);
                    } else {
                        munmap(em, (size_t)est.st_size);
                    }
                }
            }
            close(efd);
        }
    }
    double t1 = now_us();

    for (int i = 0; i < R->n_layers; i++) {
        NSString *d = [rankDir stringByAppendingFormat:@"/gpu/L%d", i];
        struct stat scst;
        NSString *scPath = [d stringByAppendingPathComponent:@"ffn_gate.scale"];
        if (stat(scPath.UTF8String, &scst) != 0) die("missing %s", scPath.UTF8String);
        uint32_t F_gpu = (uint32_t)((size_t)scst.st_size / 2);
        if (R->pf_gpu_ch[i] > F_gpu) die("L%d pf_gpu_ch=%u > F_gpu=%u", i, R->pf_gpu_ch[i], F_gpu);
        if (i == 0 && F_gpu == rank_half && (!getenv("TP2_PURE_GPU_FFN") || atoi(getenv("TP2_PURE_GPU_FFN")) != 0)) {
            R->pure_gpu_ffn = 1;
            printf("WORKER R%d: pure_gpu_ffn=1 (F_gpu=%u == rank_half: 0K ANE decode FFN, full 8K/9K ANE prefill!)\n", rank, F_gpu);
            fflush(stdout);
        }
        R->L[i].is_attn = (i % 4 == 3);
        R->L[i].F_gpu = F_gpu;
        R->L[i].ln1 = loadBuf(dev, [d stringByAppendingPathComponent:@"ln1.f32"], NULL);
        R->L[i].ln2 = loadBuf(dev, [d stringByAppendingPathComponent:@"ln2.f32"], NULL);
        R->L[i].rot_in = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mix_in.f32"], NULL);
        R->L[i].rot_out = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mix_out.f32"], NULL);
        R->L[i].rot_mlp_in = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mlp_in.f32"], NULL);
        R->L[i].rot_mlp_mid_gpu = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mlp_mid_gpu.f32"], NULL);
        if (!R->L[i].is_attn) {
            loadVQ2x16PreTiled(dev, d, @"qkv", 5120, TP2_HID, &R->L[i].qkv);
            loadVQ2x16PreTiled(dev, d, @"z", 3072, TP2_HID, &R->L[i].z);
            loadVQ2x16PreTiled(dev, d, @"out", TP2_HID, 3072, &R->L[i].out);
            R->L[i].ab   = loadBuf(dev, [d stringByAppendingPathComponent:@"ab.f16"], NULL);
            R->L[i].cw   = loadBuf(dev, [d stringByAppendingPathComponent:@"convw.f32"], NULL);
            R->L[i].dt   = loadBuf(dev, [d stringByAppendingPathComponent:@"dt.f32"], NULL);
            R->L[i].nega = loadBuf(dev, [d stringByAppendingPathComponent:@"nega.f32"], NULL);
            R->L[i].nw   = loadBuf(dev, [d stringByAppendingPathComponent:@"normw.f32"], NULL);
            R->L[i].CS = allocBuf(dev, 3 * 5120 * 4);
            R->L[i].S  = allocBuf(dev, 24 * 128 * 128 * 2); // FP16 S_x64 (37.7 MB, matches single-Mac sa!)
            R->L[i].pend_qkv = allocBuf(dev, 5120 * T * 4);
            R->L[i].pend_kh  = allocBuf(dev, 8 * T * 128 * 4);
            R->L[i].pend_dec = allocBuf(dev, 24 * T * 4);
            R->L[i].pend_U   = allocBuf(dev, 24 * T * 128 * 4);
        } else {
            loadVQ2x16PreTiled(dev, d, @"q", 6144, TP2_HID, &R->L[i].q);
            loadI8Proj(dev, d, @"k", 512, TP2_HID, &R->L[i].k);
            loadI8Proj(dev, d, @"v", 512, TP2_HID, &R->L[i].v);
            loadVQ2x16PreTiled(dev, d, @"o", TP2_HID, 3072, &R->L[i].o);
            R->L[i].qn = loadBuf(dev, [d stringByAppendingPathComponent:@"qn.f32"], NULL);
            R->L[i].kn = loadBuf(dev, [d stringByAppendingPathComponent:@"kn.f32"], NULL);
            R->L[i].K8 = allocBuf(dev, (size_t)2 * 256 * Lmax);
            R->L[i].KS = allocBuf(dev, (size_t)2 * Lmax * 2);
            R->L[i].V8 = allocBuf(dev, (size_t)2 * Lmax * 256);
            R->L[i].VS = allocBuf(dev, (size_t)2 * Lmax * 2);
            R->L[i].Vf = allocBuf(dev, (size_t)2 * Lmax * 256);
        }
        int allow_32 = (R->pf_gpu_ch[i] == 0);
        loadVQ2x64PreTiled(dev, d, @"ffn_gate", F_gpu, TP2_HID, dummy, &R->L[i].ffn_g, allow_32);
        loadVQ2x64PreTiled(dev, d, @"ffn_up",   F_gpu, TP2_HID, dummy, &R->L[i].ffn_u, allow_32);
        loadVQ2x64PreTiled(dev, d, @"ffn_down", TP2_HID, F_gpu, dummy, &R->L[i].ffn_d, allow_32);
    }
    double t2 = now_us();
    printf("WORKER LOAD Rank %d (%dL, T=%d, dec=%d, dyn_t8=%d, emb_ids=%d, pf64=%d, pf64_2=%d, pf64_4=%d, pf64_8=%d, pf_split=%uK+%uK/attn=%uK+%uK, Lmax=%u): ANE=%.2fs  GPU=%.2fs\n",
           rank, R->n_layers, T, R->has_decode, R->has_dyn_t8, R->emb_fp16 != NULL, R->has_pf64, R->has_pf64_2, R->has_pf64_4, R->has_pf64_8,
           R->pf_ane_gdn / 1024u, R->pf_gpu_gdn / 1024u, R->pf_ane_attn / 1024u, R->pf_gpu_attn / 1024u, Lmax,
           (t1 - t0) / 1e6, (t2 - t1) / 1e6);
    fflush(stdout);
}

static void resetState64(Rank64 *R, int scrub_kv) {
    for (int i = 0; i < R->n_layers; i++) {
        if (!R->L[i].is_attn) {
            if (R->L[i].CS) memset(R->L[i].CS.contents, 0, R->L[i].CS.length);
            if (R->L[i].S)  memset(R->L[i].S.contents, 0, R->L[i].S.length);
        } else if (scrub_kv && R->L[i].K8) {
            memset(R->L[i].K8.contents, 0, R->L[i].K8.length);
            memset(R->L[i].KS.contents, 0, R->L[i].KS.length);
            memset(R->L[i].V8.contents, 0, R->L[i].V8.length);
            memset(R->L[i].VS.contents, 0, R->L[i].VS.length);
            memset(R->L[i].Vf.contents, 0, R->L[i].Vf.length);
        }
    }
}

static int g_fp8_attn = 1; // TP2_FP8_ATTN=1 (default): 48-TG FP8xFP8 prefill PV (-12 ms at 28K)
static uint32_t g_attn_tk = 0u; // TP2_ATTN_TK=512|1024|2048 (0 = auto: 2048)
static int g_pf_q6 = 1; // TP2_PF_Q6=1 (default): Block-32 Q6 RDMA compression in runPrefill2048 (2.0x less RDMA!)
static int g_pf_tgpu = 128; // TP2_PF_TGPU=128 (default: 1.73x faster T=128 GPU mixer!), 64 = T=64 fallback
static int g_pf_pairs = 3;  // TP2_PF_PAIRS=3..6 for bench-pf deep cross-layer pipeline (3=384, 6=768 tok!)
static int g_pf_depth = 0;  // TP2_PF_DEPTH=0 (auto: NP-2 for NP>=4, NP-1 for NP=3)
static int g_spin_ev = 1;   // TP2_SPIN_EVENT=1 (default): MTLSharedEvent spin-poll in runVerify64 (-5 ms/verify!)
static int g_precommit = 0; // TP2_PRECOMMIT=0 (default): Mode A3 (enqueue behind GPU) beats Mode B with kaThread=ON
static int g_dense_1p = 0;  // TP2_DENSE_1P=0 (default): Metal 4.1 matmul2d split-K is 0.65 ms vs 2.0 ms at T=8!
static int g_use_mtl4 = 1;  // TP2_MTL4=1 (default on macOS 26): MTL4CommandQueue + static MTLResidencySet in runVerify64!
static int g_ka_mode = 1;   // TP2_KA=1 (default): holds peak M6 GPU clocks across 128 inter-layer RDMA bubbles!
static uint32_t g_ka_n = 2500u; // TP2_KA_N=2500 (~1.0 ms CB: 5x fewer Metal 3 commits/s while holding peak clocks!)
static int g_draft_sg = 1;  // TP2_DRAFT_SG=1|2|4 for drafter LUT4 matrices with O > 2048
static int g_pre_kv = 1;    // TP2_PRE_KV=1 (default): overlap drafter fc + 5L K/V behind runVerify64's 2-ANE head!
static int g_ffn_2sg = 0;   // TP2_FFN_2SG=0 (1-SG), 1 (2-SG for T=16 O<=5120), 2 (2-SG for T<=16 O<=5120), 3 (2-SG all FFN)
static int g_mix_sg = 0;    // TP2_MIX_SG=0 (1-SG), 1 (2-SG for O<=5120), 2 (2-SG all mixer)
static int g_r20 = 1;       // TP2_R20=1 (default): Round 20 high-occ 1-buf/4-SG/2-SG constant-LUT + fused split-K reduce (0 m4Dense2!)
static int g_t32_4sg = 1;   // TP2_T32_MODE=0 (r20 default: sg1+2sg), 1 (all 1-SG 1-buf), 2 (all 1-SG 2-buf)
static inline uint32_t t32QWriteMode(void) {
    return (g_t32_4sg == 1 && g_rdma_q8 >= 1 && g_rdma_q8 <= 3) ? (uint32_t)(g_rdma_q8 + 1) : 1u;
}
static inline uint32_t t32QBytes(void) {
    return (g_rdma_q8 == 3) ? (uint32_t)SHM_T32_Q4_BYTES
         : (g_rdma_q8 == 2) ? (uint32_t)SHM_T32_Q6_BYTES
                            : (uint32_t)SHM_T32_Q8_BYTES;
}
static uint32_t g_t32_sp = 16u; // TP2_T32_SP=16 (default): split-K splits for T=32 FFN dense LR (4|8|16)
static _Atomic int g_gpu_busy = 0;

// ---- Metal 4.1 Pipelines + Scratch ---------------------------------------------------------------------------------
typedef struct {
    int T;
    id<MTLSharedEvent> spin_ev;
    uint64_t spin_val;
    id<MTLSharedEvent> cpu_ev;
    uint64_t cpu_val;
    id<MTLComputePipelineState> rmsnorm, fwht, vq2x16, vq2x16_32, vq2x16_2sg, vq2x16_4sg, lut4, lut4_32, lut4_2sg, lut4_4sg, lut4_t32, vq2x64, vq2x64_32, vq2x64_2sg, vq2x64_4sg, ffn_sm, i8, i8_sg1, dsk, dsk_sg1, skr, dense_lr;
    id<MTLComputePipelineState> vq2x64_sg1_fr, vq2x64_4sg_fr, lut4_sg1_fr, lut4_2sg_fr, lut4_4sg_fr, vq2x16_sg1_fr, i8_fr, g_gates_fr;
    id<MTLComputePipelineState> dec_rinv, dec_rfw, dec_fwk, dec_gnfw, dec_swfw, dec_swfw_h16, g_conv_qkv;
    id<MTLComputePipelineState> g_conv, g_conv_c, g_qkv, g_gates, g_rec, g_rec_qkh, g_rec_qkh_b2, g_rec_cm_qkh_b2, g_rec_c, g_norm;
    id<MTLComputePipelineState> a_prep, a_attn, a_comb, a_comp, ka_spin;
    // T=16 B=2 batched multi-slot glue kernels
    id<MTLComputePipelineState> g_conv_qkv_b2, g_split_gates_b2, g_pack_o_b2, a_prep_b2, a_comb_b2;
    // T=8 TP2 GPU DFlash2 drafter pipelines
    id<MTLComputePipelineState> d_rms, d_gc0, d_gc1, d_gc1_ss, d_rms_app, d_qkv, d_ckv, d_ckv_idx, d_attn, d_amg, d_sw, d_fin, d_hp, d_i8;
    // T=64 prefill-only fused glue & FlashAttention pipelines
    id<MTLComputePipelineState> pf_rp3, pf_rfw4, pf_rfw8, pf_gnf4, pf_swf4, pf_fw4;
    id<MTLComputePipelineState> pf_gc, pf_gg, pf_gr, pf_aqk, pf_asm, pf_apv, pf_asm_f8, pf_asm_f8_512, pf_apv_f8, pf_apv_f8_m, pf_amg;
    id<MTLBuffer> h32, h16, hrot, qkv_or_qg, z_or_kp, vp, ab_out, conv, qh, qkh, vh, beta, dec16, o_raw;
    id<MTLBuffer> on, orot, part[3], tr32[3], tr16[3], Q8, QS, OP, MP, LP, cs, dummy, dec_inv;
    id<MTLBuffer> ffn_g32, ffn_u32, ffn_a32, ffn_arot, ffn_y16, ka_buf;
    // T=64 prefill-only scratch
    id<MTLBuffer> pf_rms_p, pf_out32, pf_kh, pf_dec, pf_Sc, pf_P8, pf_stt, pf_sta, pf_stb, pf_Ot, pf_Oa;
} PipeT;
static PipeT *g_P32 = NULL;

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
    P->a_prep   = mkP(dev, lib, @"attn_prepT_i8");
    P->ka_spin  = mkP(dev, lib, @"ka_spin");

    int is_pf = (T >= TP2_PF_T);
    P->spin_ev = [dev newSharedEvent];
    P->spin_val = 0;
    P->cpu_ev = [dev newSharedEvent];
    P->cpu_val = 0;
    if (!is_pf) {
        P->vq2x16_32    = mkP(dev, lib, @"vq2x16_mmT_lr_sg1_32");
        P->vq2x16_2sg   = mkP(dev, lib, @"vq2x16_mmT_lr_2sg_32");
        P->vq2x16_4sg   = mkP(dev, lib, @"vq2x16_mmT_lr_4sg_32");
        P->lut4_32      = mkP(dev, lib, @"lut4_mmT_lr_sg1_32");
        P->lut4_2sg     = mkP(dev, lib, @"lut4_mmT_lr_2sg_32");
        P->lut4_4sg     = mkP(dev, lib, @"lut4_mmT_lr_4sg_32");
        P->lut4_t32     = mkP(dev, lib, @"lut4_mmT_lr_t32");
        P->vq2x64_32    = mkP(dev, lib, @"vq2x64_mmT_lr_sg1_32");
        P->vq2x64_2sg   = mkP(dev, lib, @"vq2x64_mmT_lr_2sg_32");
        P->vq2x64_4sg   = mkP(dev, lib, @"vq2x64_mmT_lr_4sg_32");
        P->vq2x64_sg1_fr= mkP(dev, lib, @"vq2x64_mmT_lr_sg1_tl1");
        P->vq2x64_4sg_fr= mkP(dev, lib, @"vq2x64_mmT_lr_2sg_tl");
        P->lut4_sg1_fr  = mkP(dev, lib, @"lut4_mmT_lr_sg1_c");
        P->lut4_2sg_fr  = mkP(dev, lib, @"lut4_mmT_lr_2sg_c");
        P->lut4_4sg_fr  = mkP(dev, lib, @"lut4_mmT_lr_4sg_c");
        P->vq2x16_sg1_fr= mkP(dev, lib, @"vq2x16_mmT_lr_sg1_tl1");
        P->i8_fr        = mkP(dev, lib, @"i8_mmT_lr_fr");
        P->g_gates_fr   = mkP(dev, lib, @"gdn_gatesT_fr");
        P->i8_sg1       = mkP(dev, lib, @"i8_mmT_lr_sg1");
        P->dsk_sg1      = mkP(dev, lib, @"dense_splitk_sg1");
        P->dense_lr     = mkP(dev, lib, @"dense_lr_dec");
        P->dec_rfw      = mkP(dev, lib, @"rms_fwht_dec4");
        P->dec_fwk      = mkP(dev, lib, @"fwht_kron_dec4");
        P->dec_gnfw     = mkP(dev, lib, @"gdn_norm_fwht_dec");
        P->dec_swfw     = mkP(dev, lib, @"swiglu_fwht_dec4");
        P->dec_swfw_h16 = mkP(dev, lib, @"swiglu_fwht_dec4_h16");
        P->g_conv_qkv   = mkP(dev, lib, @"gdn_conv_qkv_dec");
        P->g_conv       = mkP(dev, lib, @"gdn_convT_tree");
        P->g_conv_c     = mkP(dev, lib, @"gdn_conv_commit");
        P->g_qkv        = mkP(dev, lib, @"gdn_qkvT");
        P->g_gates      = mkP(dev, lib, @"gdn_gatesT");
        P->g_rec        = mkP(dev, lib, @"gdn_recT_tree");
        if (T <= 16) {
            P->g_rec_qkh = mkP(dev, lib, @"gdn_recT_qkh_2sg");
            P->g_rec_qkh_b2 = mkP(dev, lib, @"gdn_recT_qkh_2sg_b2");
        }
        if (T == 8) {
            P->g_rec_cm_qkh_b2 = mkP(dev, lib, @"gdn_commit_and_recT_qkh_2sg_b2");
        }
        P->g_rec_c      = mkP(dev, lib, @"gdn_state_commit");
        P->g_norm       = mkP(dev, lib, @"gdn_normT");
        P->a_attn       = mkP(dev, lib, @"dec_attn_r4_tp2_T");
        P->a_comb       = mkP(dev, lib, @"attn_combine_gateT");
        P->a_comp       = mkP(dev, lib, @"attn_compact_kv");
        if (T == 8) {
            P->d_rms     = mkP(dev, lib, @"draft_rms_mask");
            P->d_gc0     = mkP(dev, lib, @"draft_gconv0");
            P->d_gc1     = mkP(dev, lib, @"draft_gconv1_add");
            P->d_gc1_ss  = mkP(dev, lib, @"draft_gconv1_ss");
            P->d_rms_app = mkP(dev, lib, @"draft_rms_apply");
            P->d_qkv     = mkP(dev, lib, @"draft_qkv_rope");
            P->d_ckv     = mkP(dev, lib, @"draft_ctx_kv_write");
            P->d_ckv_idx = mkP(dev, lib, @"draft_ctx_kv_write_idx");
            P->d_attn = mkP(dev, lib, @"draft_attn_ring");
            P->d_amg  = mkP(dev, lib, @"draft_attn_merge");
            P->d_sw   = mkP(dev, lib, @"draft_swiglu_f16");
            P->d_fin  = mkP(dev, lib, @"draft_final_rms_hx");
            P->d_hp   = mkP(dev, lib, @"draft_sel_hp");
            P->d_i8   = mkP(dev, lib, @"draft_i8_vec16_2r");
        } else if (T == 16 || T == 32) {
            P->g_conv_qkv_b2    = mkP(dev, lib, @"gdn_conv_qkv_dec_b2");
            P->g_split_gates_b2 = mkP(dev, lib, @"gdn_split_gates_b2");
            P->g_pack_o_b2      = mkP(dev, lib, @"gdn_pack_o_b2");
            P->a_prep_b2        = mkP(dev, lib, @"attn_prepT_i8_b2");
            P->a_comb_b2        = mkP(dev, lib, @"attn_combine_gateT_b2");
            P->d_rms     = mkP(dev, lib, @"draft_rms_mask_b");
            P->d_gc0     = mkP(dev, lib, @"draft_gconv0_b");
            P->d_gc1     = mkP(dev, lib, @"draft_gconv1_add_b");
            P->d_gc1_ss  = mkP(dev, lib, @"draft_gconv1_ss_b");
            P->d_rms_app = mkP(dev, lib, @"draft_rms_apply_b");
            P->d_qkv     = mkP(dev, lib, @"draft_qkv_rope_b");
            P->d_attn    = mkP(dev, lib, @"draft_attn_ring_b");
            P->d_amg     = mkP(dev, lib, @"draft_attn_merge_b");
            P->d_sw      = mkP(dev, lib, @"draft_swiglu_f16");
            P->d_fin     = mkP(dev, lib, @"draft_final_rms_hx_b");
            P->d_hp      = mkP(dev, lib, @"draft_sel_hp_b");
        }
    } else {
        P->lut4_t32 = mkP(dev, lib, @"lut4_mmT_lr_t32");
        P->pf_rp3   = mkP(dev, lib, @"rms_part3_pf64");
        P->pf_rfw4  = mkP(dev, lib, @"rms_fwht4_pf64");
        if (T >= 128) P->pf_rfw8 = mkP(dev, lib, @"rms_fwht8_pf64");
        P->pf_gnf4  = mkP(dev, lib, @"gdn_norm_fwht4_pf64");
        P->pf_swf4  = mkP(dev, lib, @"swiglu_fwht4_pf64");
        P->pf_fw4   = mkP(dev, lib, @"fwht4_pf64");
        P->pf_gc    = mkP(dev, lib, @"gdn_conv_qkv_pf64");
        P->pf_gg    = mkP(dev, lib, @"gdn_gates_pf64");
        P->pf_gr    = mkP(dev, lib, @"gdn_rec_pf64");
        P->pf_aqk    = mkP(dev, lib, @"attn_qk8_pf64");
        P->pf_asm    = mkP(dev, lib, @"attn_softmax8_pf64");
        P->pf_apv    = mkP(dev, lib, @"attn_pv8_pf64");
        P->pf_asm_f8 = mkP(dev, lib, @"attn_softmax8_f8_pf64");
        P->pf_asm_f8_512 = mkP(dev, lib, @"attn_softmax8_f8_tk512");
        P->pf_apv_f8 = mkP(dev, lib, @"attn_pv_f8_pf64");
        if (T >= 128) P->pf_apv_f8_m = mkP(dev, lib, @"attn_pv_f8_fused_pf64");
        P->pf_amg    = mkP(dev, lib, @"attn_merge_pf64");
    }

    P->h32 = allocBuf(dev, is_pf ? 64 : (size_t)TP2_HID * T * 4);
    P->h16 = allocBuf(dev, (size_t)TP2_HID * T * 2);
    P->hrot = allocBuf(dev, (size_t)TP2_HID * T * 2);
    P->qkv_or_qg = allocBuf(dev, (size_t)6144 * T * 4);
    P->z_or_kp = allocBuf(dev, (size_t)3072 * T * 4);
    P->vp = allocBuf(dev, (size_t)512 * T * 4);
    P->ab_out = allocBuf(dev, (size_t)64 * T * 4);
    P->conv = allocBuf(dev, is_pf ? 64 : (size_t)5120 * T * 4);
    P->qh = allocBuf(dev, (size_t)8 * T * 128 * 4);
    P->qkh = allocBuf(dev, is_pf ? 64 : (size_t)8 * 2 * T * 128 * 4);
    P->vh = allocBuf(dev, (size_t)24 * T * 128 * 4);
    P->beta = allocBuf(dev, (size_t)24 * T * 4);
    if (T == 16 || T == 32) P->dec16 = allocBuf(dev, (size_t)24 * T * 4);
    P->o_raw = allocBuf(dev, (size_t)24 * T * 128 * 4);
    P->on = allocBuf(dev, (size_t)3072 * T * 4);
    P->orot = allocBuf(dev, (size_t)3072 * T * 2);
    for (int s = 0; s < 3; s++) {
        P->part[s] = allocBuf(dev, (size_t)16 * 192 * T * 4);
        P->tr32[s] = allocBuf(dev, (size_t)192 * T * 4);
        P->tr16[s] = allocBuf(dev, (size_t)192 * T * 2);
    }
    P->Q8 = allocBuf(dev, (size_t)12 * T * 256);
    P->QS = allocBuf(dev, (size_t)12 * T * 4);
    if (!is_pf) {
        uint32_t maxNC = 96, qsp = (uint32_t)(6 * T) / 16;
        P->OP = allocBuf(dev, (size_t)2 * maxNC * qsp * 16 * 256 * 4);
        P->MP = allocBuf(dev, (size_t)2 * maxNC * qsp * 16 * 4);
        P->LP = allocBuf(dev, (size_t)2 * maxNC * qsp * 16 * 4);
        P->dec_inv = allocBuf(dev, (size_t)T * 4u < 64u ? 64u : (size_t)T * 4u);
    } else {
        size_t nrows = (size_t)12 * (size_t)(T >= 256 ? 128 : T);
        P->pf_rms_p = allocBuf(dev, (size_t)16 * T * 4);
        P->pf_out32 = allocBuf(dev, (size_t)TP2_HID * T * 4);
        P->pf_kh    = allocBuf(dev, (size_t)8 * T * 128 * 4);
        P->pf_dec   = allocBuf(dev, (size_t)24 * T * 4);
        P->pf_Sc    = allocBuf(dev, nrows * 2048u * 2u);
        P->pf_P8    = allocBuf(dev, nrows * 2048u);
        P->pf_stt   = allocBuf(dev, nrows * 2u * 4u);
        P->pf_sta   = allocBuf(dev, nrows * 2u * 4u);
        P->pf_stb   = allocBuf(dev, nrows * 2u * 4u);
        P->pf_Ot    = allocBuf(dev, g_fp8_attn ? 64u : (nrows * 256u * 4u));
        P->pf_Oa    = allocBuf(dev, nrows * 256u * 4u);
    }
    P->cs = allocBuf(dev, (size_t)T * 64 * 2 * 4);
    P->dummy = allocBuf(dev, 256);
    size_t ffn_w = is_pf ? 4096 : 9216;
    P->ffn_g32 = allocBuf(dev, ffn_w * T * 4);
    P->ffn_u32 = allocBuf(dev, ffn_w * T * 4);
    P->ffn_a32 = allocBuf(dev, is_pf ? 64 : ffn_w * T * 4);
    P->ffn_arot = allocBuf(dev, ffn_w * T * 2);
    P->ffn_y16 = allocBuf(dev, (size_t)TP2_HID * T * 2);
    P->ka_buf = allocBuf(dev, 4096);
}

static void encDense1Sub(id<MTLComputeCommandEncoder> e, PipeT *P, int s, id<MTLBuffer> W, id<MTLBuffer> x,
                         uint32_t O, uint32_t K, uint32_t K_stride, uint32_t K_off, uint32_t splits) {
    uint32_t chunk = K / splits;
    if (P->T <= 32 && P->dsk_sg1 && (O % 16u) == 0u) {
        [e setComputePipelineState:P->dsk_sg1];
        [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1]; [e setBuffer:P->part[s] offset:0 atIndex:2];
        [e setBytes:&O length:4 atIndex:3]; [e setBytes:&K length:4 atIndex:4]; [e setBytes:&chunk length:4 atIndex:5];
        [e setBytes:&K_stride length:4 atIndex:6]; [e setBytes:&K_off length:4 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(O / 16u, splits, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    [e setComputePipelineState:P->dsk];
    [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1]; [e setBuffer:P->part[s] offset:0 atIndex:2];
    [e setBytes:&O length:4 atIndex:3]; [e setBytes:&K length:4 atIndex:4]; [e setBytes:&chunk length:4 atIndex:5];
    [e setBytes:&K_stride length:4 atIndex:6]; [e setBytes:&K_off length:4 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(O / 32, splits, (P->T >= 256) ? (P->T / 128) : 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static void encDense1(id<MTLComputeCommandEncoder> e, PipeT *P, int s, id<MTLBuffer> W, id<MTLBuffer> x, uint32_t O, uint32_t K, uint32_t splits) {
    encDense1Sub(e, P, s, W, x, O, K, K, 0, splits);
}
static void encDense2(id<MTLComputeCommandEncoder> e, PipeT *P, int s, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t O, uint32_t splits, uint32_t wf16) {
    uint32_t n = O * (uint32_t)P->T;
    [e setComputePipelineState:P->skr];
    [e setBuffer:P->part[s] offset:0 atIndex:0]; [e setBuffer:y32 offset:0 atIndex:1]; [e setBuffer:y16 offset:0 atIndex:2];
    [e setBytes:&n length:4 atIndex:3]; [e setBytes:&splits length:4 atIndex:4]; [e setBytes:&wf16 length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
static void encDense1Pass(id<MTLComputeCommandEncoder> e, PipeT *P, id<MTLBuffer> W, id<MTLBuffer> x,
                          id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t O, uint32_t K, uint32_t wf16) {
    [e setComputePipelineState:P->dense_lr];
    [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1];
    [e setBuffer:y32 offset:0 atIndex:2]; [e setBuffer:y16 offset:0 atIndex:3];
    [e setBytes:&O length:4 atIndex:4]; [e setBytes:&K length:4 atIndex:5]; [e setBytes:&wf16 length:4 atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(O, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static void encVQ2x16Body(id<MTLComputeCommandEncoder> e, PipeT *P, int s, VQProj *pr, id<MTLBuffer> x, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    if (P->T <= 16) {
        id<MTLComputePipelineState> p32 = nil;
        if (!pr->is_scalar && P->vq2x16_32) p32 = P->vq2x16_32;
        else if (pr->is_scalar && pr->is_tiled32 && P->T == 8 && P->lut4_32) p32 = P->lut4_32;
        if (p32) {
            [e setComputePipelineState:p32];
            [e setBuffer:pr->idx offset:0 atIndex:0]; [e setBuffer:pr->lut offset:0 atIndex:1]; [e setBuffer:pr->sc offset:0 atIndex:2];
            [e setBuffer:x offset:0 atIndex:3]; [e setBuffer:pr->lra offset:0 atIndex:4]; [e setBuffer:P->tr16[s] offset:0 atIndex:5];
            [e setBuffer:y32 offset:0 atIndex:6]; [e setBuffer:y16 offset:0 atIndex:7];
            [e setBytes:&pr->O length:4 atIndex:8]; [e setBytes:&pr->K length:4 atIndex:9]; [e setBytes:&pr->R_LR length:4 atIndex:10];
            [e setBytes:&wf16 length:4 atIndex:11];
            [e dispatchThreadgroups:MTLSizeMake(pr->O / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
    }
    id<MTLComputePipelineState> p64 = pr->is_scalar ? ((pr->is_tiled32 && P->lut4_t32) ? P->lut4_t32 : P->lut4) : P->vq2x16;
    [e setComputePipelineState:p64];
    [e setBuffer:pr->idx offset:0 atIndex:0]; [e setBuffer:pr->lut offset:0 atIndex:1]; [e setBuffer:pr->sc offset:0 atIndex:2];
    [e setBuffer:x offset:0 atIndex:3]; [e setBuffer:pr->lra offset:0 atIndex:4]; [e setBuffer:P->tr16[s] offset:0 atIndex:5];
    [e setBuffer:y32 offset:0 atIndex:6]; [e setBuffer:y16 offset:0 atIndex:7];
    [e setBytes:&pr->O length:4 atIndex:8]; [e setBytes:&pr->K length:4 atIndex:9]; [e setBytes:&pr->R_LR length:4 atIndex:10];
    [e setBytes:&wf16 length:4 atIndex:11];
    MTLSize g = (P->T >= 256) ? MTLSizeMake(P->T / 128, pr->O / 64, 1) : MTLSizeMake(pr->O / 64, 1, 1);
    [e dispatchThreadgroups:g threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static void encVQ2x64BodySub(id<MTLComputeCommandEncoder> e, PipeT *P, int s, VQProj *pr,
                             uint32_t row_off, uint32_t O_sub, uint32_t K_sub, uint32_t K_off,
                             id<MTLBuffer> x, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    if (P->T <= 16 && pr->is_tiled32 && P->vq2x64_32 && row_off == 0 && K_off == 0 && K_sub == pr->K) {
        [e setComputePipelineState:P->vq2x64_32];
        [e setBuffer:pr->idx offset:0 atIndex:0]; [e setBuffer:pr->lut offset:0 atIndex:1]; [e setBuffer:pr->sc offset:0 atIndex:2];
        [e setBuffer:x offset:0 atIndex:3]; [e setBuffer:pr->lra offset:0 atIndex:4]; [e setBuffer:P->tr16[s] offset:0 atIndex:5];
        [e setBuffer:y32 offset:0 atIndex:6]; [e setBuffer:y16 offset:0 atIndex:7];
        [e setBytes:&O_sub length:4 atIndex:8]; [e setBytes:&K_sub length:4 atIndex:9]; [e setBytes:&pr->R_LR length:4 atIndex:10];
        [e setBytes:&wf16 length:4 atIndex:11];
        [e dispatchThreadgroups:MTLSizeMake(O_sub / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    NSUInteger idx_off = (NSUInteger)(row_off / 64u) * (NSUInteger)(pr->K / 64u) * 128u * 12u;
    NSUInteger sc_off  = (NSUInteger)row_off * 2u;
    NSUInteger lra_off = (NSUInteger)row_off * (NSUInteger)pr->R_LR * 2u;
    [e setComputePipelineState:P->vq2x64];
    [e setBuffer:pr->idx offset:idx_off atIndex:0]; [e setBuffer:pr->lut offset:0 atIndex:1]; [e setBuffer:pr->sc offset:sc_off atIndex:2];
    [e setBuffer:x offset:0 atIndex:3]; [e setBuffer:pr->lra offset:lra_off atIndex:4]; [e setBuffer:P->tr16[s] offset:0 atIndex:5];
    [e setBuffer:y32 offset:0 atIndex:6]; [e setBuffer:y16 offset:0 atIndex:7];
    [e setBytes:&O_sub length:4 atIndex:8]; [e setBytes:&K_sub length:4 atIndex:9]; [e setBytes:&pr->R_LR length:4 atIndex:10];
    [e setBytes:&wf16 length:4 atIndex:11]; [e setBytes:&pr->K length:4 atIndex:12]; [e setBytes:&K_off length:4 atIndex:13];
    MTLSize g = (P->T >= 256) ? MTLSizeMake(P->T / 128, O_sub / 64, 1) : MTLSizeMake(O_sub / 64, 1, 1);
    [e dispatchThreadgroups:g threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static void encVQ2x64Body(id<MTLComputeCommandEncoder> e, PipeT *P, int s, VQProj *pr, id<MTLBuffer> x, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    encVQ2x64BodySub(e, P, s, pr, 0, pr->O, pr->K, 0, x, y32, y16, wf16);
}
static void encI8Body(id<MTLComputeCommandEncoder> e, PipeT *P, int s, I8Proj *pr, id<MTLBuffer> x, id<MTLBuffer> y32) {
    [e setComputePipelineState:P->i8];
    [e setBuffer:pr->w8 offset:0 atIndex:0]; [e setBuffer:pr->sc offset:0 atIndex:1]; [e setBuffer:x offset:0 atIndex:2];
    [e setBuffer:pr->lra offset:0 atIndex:3]; [e setBuffer:P->tr16[s] offset:0 atIndex:4]; [e setBuffer:y32 offset:0 atIndex:5];
    [e setBytes:&pr->O length:4 atIndex:6]; [e setBytes:&pr->K length:4 atIndex:7]; [e setBytes:&pr->R_LR length:4 atIndex:8];
    MTLSize g = (P->T >= 256) ? MTLSizeMake(P->T / 128, pr->O / 32, 1) : MTLSizeMake(pr->O / 32, 1, 1);
    [e dispatchThreadgroups:g threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encodeHalfMixer(id<MTLComputeCommandEncoder> e, PipeT *P, LayerGPU *L, uint32_t Lmax,
                            id<MTLBuffer> xbuf, id<MTLBuffer> out_f16,
                            uint32_t p0, const TreeGDNPrm *tp, const AttnPrm *ap_in) {
    int T = P->T;
    float eps = 1e-6f;
    uint32_t wh16 = L->is_attn ? 0u : 1u;
    [e setComputePipelineState:P->dec_rfw];
    [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:L->ln1 offset:0 atIndex:1]; [e setBuffer:L->rot_in offset:0 atIndex:2];
    [e setBuffer:P->dec_inv offset:0 atIndex:3]; [e setBuffer:P->hrot offset:0 atIndex:4]; [e setBuffer:P->h16 offset:0 atIndex:5];
    [e setBytes:&wh16 length:4 atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(5, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    int use_1p = (g_dense_1p && P->dense_lr && T == 8);
    if (!L->is_attn) {
        if (use_1p) {
            encDense1Pass(e, P, L->qkv.lrb, P->hrot, P->tr32[0], P->tr16[0], L->qkv.R_LR, TP2_HID, 1);
            encDense1Pass(e, P, L->z.lrb,   P->hrot, P->tr32[1], P->tr16[1], L->z.R_LR,   TP2_HID, 1);
            encDense1Pass(e, P, L->ab,      P->h16,  P->ab_out,  P->dummy,   64,          TP2_HID, 0);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            encDense1(e, P, 0, L->qkv.lrb, P->hrot, L->qkv.R_LR, TP2_HID, 8);
            encDense1(e, P, 1, L->z.lrb,   P->hrot, L->z.R_LR,   TP2_HID, 8);
            encDense1(e, P, 2, L->ab,      P->h16,  64,          TP2_HID, 8);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->qkv.R_LR, 8, 1);
            encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->z.R_LR,   8, 1);
            encDense2(e, P, 2, P->ab_out,  P->dummy,   64,          8, 0);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [e setComputePipelineState:P->g_gates];
        [e setBuffer:P->ab_out offset:0 atIndex:0]; [e setBuffer:L->dt offset:0 atIndex:1]; [e setBuffer:L->nega offset:0 atIndex:2];
        [e setBuffer:P->beta offset:0 atIndex:3]; [e setBuffer:L->pend_dec offset:0 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(24, T, 1)];

        encVQ2x16Body(e, P, 0, &L->qkv, P->hrot, L->pend_qkv, P->dummy, 0);
        encVQ2x16Body(e, P, 1, &L->z,   P->hrot, P->z_or_kp,  P->dummy, 0);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->g_conv_qkv];
        [e setBuffer:L->pend_qkv offset:0 atIndex:0]; [e setBuffer:L->CS offset:0 atIndex:1];
        [e setBuffer:L->cw offset:0 atIndex:2]; [e setBuffer:P->qh offset:0 atIndex:3];
        [e setBuffer:L->pend_kh offset:0 atIndex:4]; [e setBuffer:P->vh offset:0 atIndex:5];
        [e setBuffer:P->qkh offset:0 atIndex:6]; [e setBytes:tp length:sizeof(*tp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (P->g_rec_qkh) {
            [e setComputePipelineState:P->g_rec_qkh];
            [e setBuffer:P->qkh offset:0 atIndex:0]; [e setBuffer:P->vh offset:0 atIndex:1];
            [e setBuffer:L->pend_dec offset:0 atIndex:2]; [e setBuffer:P->beta offset:0 atIndex:3];
            [e setBuffer:L->S offset:0 atIndex:4]; [e setBuffer:P->o_raw offset:0 atIndex:5]; [e setBuffer:L->pend_U offset:0 atIndex:6];
            [e setBytes:tp length:sizeof(*tp) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(24, 2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [e setComputePipelineState:P->g_rec];
            [e setBuffer:P->qh offset:0 atIndex:0]; [e setBuffer:L->pend_kh offset:0 atIndex:1]; [e setBuffer:P->vh offset:0 atIndex:2];
            [e setBuffer:L->pend_dec offset:0 atIndex:3]; [e setBuffer:P->beta offset:0 atIndex:4];
            [e setBuffer:L->S offset:0 atIndex:5]; [e setBuffer:P->o_raw offset:0 atIndex:6]; [e setBuffer:L->pend_U offset:0 atIndex:7];
            [e setBytes:tp length:sizeof(*tp) atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->dec_gnfw];
        [e setBuffer:P->o_raw offset:0 atIndex:0]; [e setBuffer:P->z_or_kp offset:0 atIndex:1];
        [e setBuffer:L->nw offset:0 atIndex:2]; [e setBuffer:L->rot_out offset:0 atIndex:3];
        [e setBuffer:P->orot offset:0 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(3, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (use_1p) {
            encDense1Pass(e, P, L->out.lrb, P->orot, P->tr32[0], P->tr16[0], L->out.R_LR, 3072, 1);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            encDense1(e, P, 0, L->out.lrb, P->orot, L->out.R_LR, 3072, 6);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->out.R_LR, 6, 1);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        encVQ2x16Body(e, P, 0, &L->out, P->orot, P->dummy, out_f16, 1);
    } else {
        if (use_1p) {
            encDense1Pass(e, P, L->q.lrb, P->hrot, P->tr32[0], P->tr16[0], L->q.R_LR, TP2_HID, 1);
            encDense1Pass(e, P, L->k.lrb, P->hrot, P->tr32[1], P->tr16[1], L->k.R_LR, TP2_HID, 1);
            encDense1Pass(e, P, L->v.lrb, P->hrot, P->tr32[2], P->tr16[2], L->v.R_LR, TP2_HID, 1);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            encDense1(e, P, 0, L->q.lrb, P->hrot, L->q.R_LR, TP2_HID, 8);
            encDense1(e, P, 1, L->k.lrb, P->hrot, L->k.R_LR, TP2_HID, 8);
            encDense1(e, P, 2, L->v.lrb, P->hrot, L->v.R_LR, TP2_HID, 8);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->q.R_LR, 8, 1);
            encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->k.R_LR, 8, 1);
            encDense2(e, P, 2, P->tr32[2], P->tr16[2], L->v.R_LR, 8, 1);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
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
        [e setBuffer:L->Vf offset:0 atIndex:15];
        [e dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        AttnPrm ap = *ap_in;
        uint32_t n = p0 + (uint32_t)T;
        uint32_t ck = (n <= 1024) ? 256 : ((n <= 4096) ? 512 : ((n <= 16384) ? 2048 : 4096));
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

        [e setComputePipelineState:P->dec_fwk];
        [e setBuffer:P->on offset:0 atIndex:0]; [e setBuffer:L->rot_out offset:0 atIndex:1]; [e setBuffer:P->orot offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(3, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (use_1p) {
            encDense1Pass(e, P, L->o.lrb, P->orot, P->tr32[0], P->tr16[0], L->o.R_LR, 3072, 1);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            encDense1(e, P, 0, L->o.lrb, P->orot, L->o.R_LR, 3072, 6);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->o.R_LR, 6, 1);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        encVQ2x16Body(e, P, 0, &L->o, P->orot, P->dummy, out_f16, 1);
    }
}

static void encodeGpuFFNSlice(id<MTLComputeCommandEncoder> e, PipeT *P, LayerGPU *L,
                              id<MTLBuffer> xbuf, id<MTLBuffer> y_out_f16) {
    int T = P->T;
    int use_1p = (g_dense_1p && P->dense_lr && T == 8);
    uint32_t wh0 = 0u;
    [e setComputePipelineState:P->dec_rfw];
    [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:L->ln2 offset:0 atIndex:1]; [e setBuffer:L->rot_mlp_in offset:0 atIndex:2];
    [e setBuffer:P->dec_inv offset:0 atIndex:3]; [e setBuffer:P->hrot offset:0 atIndex:4]; [e setBuffer:P->h16 offset:0 atIndex:5];
    [e setBytes:&wh0 length:4 atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(5, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (L->ffn_g.R_LR > 0) {
        if (use_1p) {
            encDense1Pass(e, P, L->ffn_g.lrb, P->hrot, P->tr32[0], P->tr16[0], L->ffn_g.R_LR, TP2_HID, 1);
            encDense1Pass(e, P, L->ffn_u.lrb, P->hrot, P->tr32[1], P->tr16[1], L->ffn_u.R_LR, TP2_HID, 1);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            uint32_t gu_sp = (P->dsk_sg1 && L->ffn_g.R_LR <= 32) ? 16u : 8u;
            encDense1(e, P, 0, L->ffn_g.lrb, P->hrot, L->ffn_g.R_LR, TP2_HID, gu_sp);
            encDense1(e, P, 1, L->ffn_u.lrb, P->hrot, L->ffn_u.R_LR, TP2_HID, gu_sp);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->ffn_g.R_LR, gu_sp, 1);
            encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->ffn_u.R_LR, gu_sp, 1);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
    if (P->dec_swfw_h16) {
        encVQ2x64Body(e, P, 0, &L->ffn_g, P->hrot, P->dummy, P->ffn_g32, 1);
        encVQ2x64Body(e, P, 1, &L->ffn_u, P->hrot, P->dummy, P->ffn_u32, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:P->dec_swfw_h16];
    } else {
        encVQ2x64Body(e, P, 0, &L->ffn_g, P->hrot, P->ffn_g32, P->dummy, 0);
        encVQ2x64Body(e, P, 1, &L->ffn_u, P->hrot, P->ffn_u32, P->dummy, 0);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:P->dec_swfw];
    }
    [e setBuffer:P->ffn_g32 offset:0 atIndex:0]; [e setBuffer:P->ffn_u32 offset:0 atIndex:1];
    [e setBuffer:L->rot_mlp_mid_gpu offset:0 atIndex:2]; [e setBuffer:P->ffn_arot offset:0 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(L->F_gpu / 1024, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    uint32_t d_splits = (P->dsk_sg1 && L->ffn_d.R_LR <= 32 && (L->F_gpu % 512u) == 0u) ? 16u : ((L->F_gpu % 8u == 0u) ? 8u : 4u);
    if (L->ffn_d.R_LR > 0) {
        if (use_1p) {
            encDense1Pass(e, P, L->ffn_d.lrb, P->ffn_arot, P->tr32[0], P->tr16[0], L->ffn_d.R_LR, L->F_gpu, 1);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            encDense1(e, P, 0, L->ffn_d.lrb, P->ffn_arot, L->ffn_d.R_LR, L->F_gpu, d_splits);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->ffn_d.R_LR, d_splits, 1);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
    encVQ2x64Body(e, P, 0, &L->ffn_d, P->ffn_arot, P->dummy, y_out_f16, 1);
}

// ---- TP2 Metal 4.1 GPU DFlash2 Drafter (5 layers, 460/498 MB per Mac, ~4.2 ms GPU + direct 2-ANE head_T8!) ---------
typedef struct { id<MTLBuffer> idx, lut, sc; uint32_t O, K; } DLut4;
typedef struct { id<MTLBuffer> w8, sc; uint32_t O, K; } DI8;
typedef struct {
    id<MTLBuffer> in_ln, post_ln, qn, kn, abase, mbase;
    DI8 akp, mkp;
    DLut4 q, k, v, o, gate, up, down;
    id<MTLBuffer> ring_K, ring_V; // [4, 2056, 128] fp16 (0..2047 ring, 2048..2055 block)
} DLayer;
typedef struct {
    int ready, rank;
    uint32_t F_mlp; // 8192 (R0) or 9216 (R1)
    id<MTLBuffer> hidden_norm, final_norm, head_nw, mask_emb, sel_hp;
    DLut4 fc;       // O=5120, K=12800 (scale pre-multiplied by 1/16 to guarantee zero fp16 overflow!)
    DLayer L[5];
    id<MTLBuffer> x32, n16, g0_16, dyn32, q32, k32, v32, pre_k32, pre_v32, Q16, attn_out16, y16;
    id<MTLBuffer> ffn_g32, ffn_u32, ffn_a16, OP, MP, LP, vis, qcs, ccs, feat16, fused32, fused16;
    id<MTLBuffer> x_norm16, hx16, r_out, hp_out, part_ss, dummy;
    int64_t slot_pos[2048];
    uint16_t *last_taps_rank; // [TP2_MAX_T, 12800] fp16 (R0: [0..12799], R1: [12800..25599])
    int last_T;
    int pre_kv_valid;         // 0, 8, 16, or 32: number of rows precomputed in pre_k32/pre_v32 during head!
    int pre_kv_slot[4];       // slot_id owning ch 0..3 (8 rows each) in pre_k32/pre_v32, or -1
    uint64_t pre_kv_ev;       // Pd->spin_ev value signaled when pre_k32/pre_v32 GPU CB finishes
    // Batched drafter scratch (T_max = 32 = 4 slots x 8 rows!)
    int b_ready;
    id<MTLBuffer> bx32, bn16, bg0_16, bdyn32, bq32, bk32, bv32, battn_out16, by16;
    id<MTLBuffer> bffn_g32, bffn_u32, bffn_a16, bx_norm16, bhx16, br_out, bhp_out, bpart_ss;
    id<MTLBuffer> bQ16[4], bOP[4], bMP[4], bLP[4], bvis[4], bqcs[4], bccs[4];
} GpuDrafter;
static GpuDrafter g_gd;

typedef struct { uint32_t max_slot, ck, nc, pad; } DraftAttnPrm;

static DLut4 loadDLut4(id<MTLDevice> dev, NSString *dir, NSString *pfx, uint32_t O, uint32_t K, float sc_mul, size_t *tot) {
    DLut4 w;
    size_t b0 = 0, b1 = 0, b2 = 0;
    w.idx = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lut4t32", pfx], &b0);
    w.lut = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lut", pfx], &b1);
    w.sc  = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.scale", pfx], &b2);
    w.O = O; w.K = K;
    if (sc_mul != 1.0f) {
        _Float16 *sp = (_Float16 *)w.sc.contents;
        for (uint32_t i = 0; i < O; i++) sp[i] = (_Float16)((float)sp[i] * sc_mul);
    }
    if (tot) *tot += b0 + b1 + b2;
    return w;
}
static DI8 loadDI8(id<MTLDevice> dev, NSString *dir, NSString *pfx, uint32_t O, uint32_t K, size_t *tot) {
    DI8 w;
    size_t b0 = 0, b1 = 0;
    w.w8 = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.i8", pfx], &b0);
    w.sc = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.scale", pfx], &b1);
    w.O = O; w.K = K;
    if (tot) *tot += b0 + b1;
    return w;
}
static void resetGpuDrafter(GpuDrafter *gd) {
    if (!gd || !gd->ready) return;
    for (int i = 0; i < 2048; i++) gd->slot_pos[i] = -1;
    gd->pre_kv_valid = 0;
    for (int k = 0; k < 4; k++) gd->pre_kv_slot[k] = -1;
    gd->pre_kv_ev = 0;
}
static inline void waitPreKvCPU(PipeT *Pd) {
    if (g_gd.ready && g_gd.pre_kv_ev > 0 && Pd && Pd->spin_ev != nil) {
        while (Pd->spin_ev.signaledValue < g_gd.pre_kv_ev) {}
        g_gd.pre_kv_ev = 0;
    }
}
static void loadGpuDrafter(id<MTLDevice> dev, NSString *dir, int rank, GpuDrafter *gd) {
    memset((void *)gd, 0, sizeof *gd);
    gd->rank = rank;
    // Auto-detect F_mlp from L0/gate.scale (supports both 8192/9216 and balanced 8704/8704!)
    NSString *gs0 = [dir stringByAppendingPathComponent:@"L0/gate.scale"];
    NSDictionary *attrs = [[NSFileManager defaultManager] attributesOfItemAtPath:gs0 error:nil];
    unsigned long long gsz = attrs ? [attrs fileSize] : 0ULL;
    gd->F_mlp = (gsz >= 1024ULL && (gsz % 2ULL) == 0ULL) ? (uint32_t)(gsz / 2ULL) : ((rank == 0) ? 8192u : 9216u);
    size_t tot = 0, b = 0;
    gd->hidden_norm = loadBuf(dev, [dir stringByAppendingPathComponent:@"hidden_norm.f32"], &b); tot += b;
    gd->final_norm  = loadBuf(dev, [dir stringByAppendingPathComponent:@"final_norm.f32"], &b); tot += b;
    gd->head_nw     = loadBuf(dev, [dir stringByAppendingPathComponent:@"head_normw.f32"], &b); tot += b;
    gd->mask_emb    = loadBuf(dev, [dir stringByAppendingPathComponent:@"mask_emb.f16"], &b); tot += b;
    gd->sel_hp      = loadBuf(dev, [dir stringByAppendingPathComponent:@"selector_hp.f16"], &b); tot += b;
    gd->fc = loadDLut4(dev, dir, @"fc", 5120u, 12800u, 1.0f / 16.0f, &tot);
    for (int i = 0; i < 5; i++) {
        NSString *ld = [dir stringByAppendingFormat:@"/L%d", i];
        DLayer *L = &gd->L[i];
        L->in_ln   = loadBuf(dev, [ld stringByAppendingPathComponent:@"in_ln.f32"], &b); tot += b;
        L->post_ln = loadBuf(dev, [ld stringByAppendingPathComponent:@"post_ln.f32"], &b); tot += b;
        L->qn      = loadBuf(dev, [ld stringByAppendingPathComponent:@"q_norm.f32"], &b); tot += b;
        L->kn      = loadBuf(dev, [ld stringByAppendingPathComponent:@"k_norm.f32"], &b); tot += b;
        L->abase   = loadBuf(dev, [ld stringByAppendingPathComponent:@"abase.f32"], &b); tot += b;
        L->mbase   = loadBuf(dev, [ld stringByAppendingPathComponent:@"mbase.f32"], &b); tot += b;
        L->akp  = loadDI8(dev, ld, @"akp", 1280u, 5120u, &tot);
        L->mkp  = loadDI8(dev, ld, @"mkp", 1280u, 5120u, &tot);
        L->q    = loadDLut4(dev, ld, @"q", 2048u, 5120u, 1.0f, &tot);
        L->k    = loadDLut4(dev, ld, @"k", 512u, 5120u, 1.0f, &tot);
        L->v    = loadDLut4(dev, ld, @"v", 512u, 5120u, 1.0f, &tot);
        L->o    = loadDLut4(dev, ld, @"o", 5120u, 2048u, 1.0f / 256.0f, &tot);
        L->gate = loadDLut4(dev, ld, @"gate", gd->F_mlp, 5120u, 1.0f, &tot);
        L->up   = loadDLut4(dev, ld, @"up",   gd->F_mlp, 5120u, 1.0f, &tot);
        L->down = loadDLut4(dev, ld, @"down", 5120u, gd->F_mlp, 1.0f / 256.0f, &tot);
        L->ring_K = allocBuf(dev, (size_t)4 * 2056u * 128u * 2u);
        L->ring_V = allocBuf(dev, (size_t)4 * 2056u * 128u * 2u);
    }
    gd->x32 = allocBuf(dev, 5120u * 8u * 4u);
    gd->n16 = allocBuf(dev, 5120u * 8u * 2u);
    gd->g0_16 = allocBuf(dev, 5120u * 8u * 2u);
    gd->dyn32 = allocBuf(dev, 1280u * 8u * 4u);
    gd->q32 = allocBuf(dev, 2048u * 8u * 4u);
    gd->k32 = allocBuf(dev, 5u * 512u * 8u * 4u);
    gd->v32 = allocBuf(dev, 5u * 512u * 8u * 4u);
    gd->pre_k32 = allocBuf(dev, 4u * 5u * 512u * 8u * 4u);
    gd->pre_v32 = allocBuf(dev, 4u * 5u * 512u * 8u * 4u);
    gd->Q16 = allocBuf(dev, 4u * 32u * 128u * 2u);
    gd->attn_out16 = allocBuf(dev, 2048u * 8u * 2u);
    gd->y16 = allocBuf(dev, 5120u * 8u * 2u);
    gd->ffn_g32 = allocBuf(dev, 9216u * 8u * 4u);
    gd->ffn_u32 = allocBuf(dev, 9216u * 8u * 4u);
    gd->ffn_a16 = allocBuf(dev, 9216u * 8u * 2u);
    gd->OP = allocBuf(dev, 4u * 4u * 32u * 128u * 4u);
    gd->MP = allocBuf(dev, 4u * 4u * 32u * 4u);
    gd->LP = allocBuf(dev, 4u * 4u * 32u * 4u);
    gd->vis = allocBuf(dev, 8u * 2048u);
    gd->qcs = allocBuf(dev, 8u * 64u * 2u * 4u);
    gd->ccs = allocBuf(dev, 16u * 64u * 2u * 4u);
    gd->feat16 = allocBuf(dev, 12800u * 8u * 2u);
    gd->fused32 = allocBuf(dev, 5120u * 8u * 4u);
    gd->fused16 = allocBuf(dev, 5120u * 8u * 2u);
    gd->x_norm16 = allocBuf(dev, 5120u * 8u * 2u);
    gd->hx16 = allocBuf(dev, 5120u * 8u * 2u);
    gd->r_out = allocBuf(dev, 8u * 4u);
    gd->hp_out = allocBuf(dev, 7u * 256u * 2u);
    gd->part_ss = allocBuf(dev, 20u * 8u * 4u);
    gd->dummy = allocBuf(dev, 256u);
    // Batched drafter scratch (T_max = 32 -> supports both B=2 T=16 and B=3..4 T=32!)
    gd->bx32        = allocBuf(dev, 5120u * 32u * 4u);
    gd->bn16        = allocBuf(dev, 5120u * 32u * 2u);
    gd->bg0_16      = allocBuf(dev, 5120u * 32u * 2u);
    gd->bdyn32      = allocBuf(dev, 1280u * 32u * 4u);
    gd->bq32        = allocBuf(dev, 2048u * 32u * 4u);
    gd->bk32        = allocBuf(dev, 512u * 32u * 4u);
    gd->bv32        = allocBuf(dev, 512u * 32u * 4u);
    gd->battn_out16 = allocBuf(dev, 2048u * 32u * 2u);
    gd->by16        = allocBuf(dev, 5120u * 32u * 2u);
    gd->bffn_g32    = allocBuf(dev, 9216u * 32u * 4u);
    gd->bffn_u32    = allocBuf(dev, 9216u * 32u * 4u);
    gd->bffn_a16    = allocBuf(dev, 9216u * 32u * 2u);
    gd->bx_norm16   = allocBuf(dev, 5120u * 32u * 2u);
    gd->bhx16       = allocBuf(dev, 4u * 5120u * 8u * 2u);
    gd->br_out      = allocBuf(dev, 4u * 8u * 4u);
    gd->bhp_out     = allocBuf(dev, 4u * 7u * 256u * 2u);
    gd->bpart_ss    = allocBuf(dev, 20u * 32u * 4u);
    for (int b = 0; b < 4; b++) {
        gd->bQ16[b] = allocBuf(dev, 4u * 32u * 128u * 2u);
        gd->bOP[b]  = allocBuf(dev, 4u * 4u * 32u * 128u * 4u);
        gd->bMP[b]  = allocBuf(dev, 4u * 4u * 32u * 4u);
        gd->bLP[b]  = allocBuf(dev, 4u * 4u * 32u * 4u);
        gd->bvis[b] = allocBuf(dev, 8u * 2048u);
        gd->bqcs[b] = allocBuf(dev, 8u * 64u * 2u * 4u);
        gd->bccs[b] = allocBuf(dev, 16u * 64u * 2u * 4u);
    }
    gd->b_ready = 1;
    if (posix_memalign((void **)&gd->last_taps_rank, 64, (size_t)TP2_MAX_T * 12800u * 2u) != 0) die("alloc last_taps_rank");
    memset(gd->last_taps_rank, 0, (size_t)TP2_MAX_T * 12800u * 2u);
    gd->ready = 1;
    resetGpuDrafter(gd);
    printf("WORKER R%d: TP2 Metal GPU DFlash2 drafter loaded from %s (%.1f MB, F_mlp=%u)\n",
           rank, dir.UTF8String, (double)tot / (1024.0 * 1024.0), gd->F_mlp);
    fflush(stdout);
}

static inline void captureTapRankRange(const uint16_t *x_ht, int tap_idx, int T_stride, int t_off, int nv, uint16_t *dst_base) {
    if (!g_gd.ready || !dst_base) return;
    int c0 = 0, c1 = 0, dst_off = 0;
    if (g_gd.rank == 0) {
        if (tap_idx == 0)      { c0 = 0; c1 = 5120; dst_off = 0; }
        else if (tap_idx == 1) { c0 = 0; c1 = 5120; dst_off = 5120; }
        else if (tap_idx == 2) { c0 = 0; c1 = 2560; dst_off = 10240; }
        else return;
    } else {
        if (tap_idx == 2)      { c0 = 2560; c1 = 5120; dst_off = 0; }
        else if (tap_idx == 3) { c0 = 0;    c1 = 5120; dst_off = 2560; }
        else if (tap_idx == 4) { c0 = 0;    c1 = 5120; dst_off = 7680; }
        else return;
    }
    int nc = c1 - c0;
    for (int t = 0; t < nv; t++) {
        uint16_t *dst = dst_base + (size_t)t * 12800u + (size_t)dst_off;
        for (int k = 0; k < nc; k++) {
            dst[k] = x_ht[(size_t)(c0 + k) * (size_t)T_stride + (size_t)(t_off + t)];
        }
    }
}

static inline void captureTapRank(const uint16_t *x_ht, int tap_idx, int T) {
    captureTapRankRange(x_ht, tap_idx, T, 0, T, g_gd.last_taps_rank);
}

static inline void add2F16(const _Float16 *a, const _Float16 *b, _Float16 *dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t va = vld1q_f16((const float16_t *)(a + i));
        float16x8_t vb = vld1q_f16((const float16_t *)(b + i));
        vst1q_f16((float16_t *)(dst + i), vaddq_f16(va, vb));
    }
    for (; i < n; i++) dst[i] = (_Float16)((float)a[i] + (float)b[i]);
}

static inline void add2F16ToF32Scale16(const _Float16 *a, const _Float16 *b, float *dst, size_t n) {
    float32x4_t v16 = vdupq_n_f32(16.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t va = vld1q_f16((const float16_t *)(a + i));
        float16x8_t vb = vld1q_f16((const float16_t *)(b + i));
        float32x4_t lo = vmulq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(va)),  vcvt_f32_f16(vget_low_f16(vb))),  v16);
        float32x4_t hi = vmulq_f32(vaddq_f32(vcvt_f32_f16(vget_high_f16(va)), vcvt_f32_f16(vget_high_f16(vb))), v16);
        vst1q_f32(dst + i, lo);
        vst1q_f32(dst + i + 4, hi);
    }
    for (; i < n; i++) dst[i] = ((float)a[i] + (float)b[i]) * 16.0f;
}

static void fillDraftRope(float *cs, const int64_t *pos, int n) {
    static double inv64[64];
    static int init = 0;
    if (!init) {
        for (int j = 0; j < 64; j++) inv64[j] = 1.0 / pow(10000000.0, (double)(2 * j) / 128.0);
        init = 1;
    }
    for (int t = 0; t < n; t++) {
        double p = (double)pos[t];
        for (int j = 0; j < 64; j++) {
            double ang = p * inv64[j];
            cs[(t * 64 + j) * 2]     = (float)cos(ang);
            cs[(t * 64 + j) * 2 + 1] = (float)sin(ang);
        }
    }
}

// ---- Metal 4 (macOS 26+) Static-Residency Low-Latency Verify Encoders ----------------------------------------------
API_AVAILABLE(macos(26.0))
typedef struct {
    int ready;
    id<MTL4CommandQueue> q4;
    id<MTLResidencySet> rs;
    id<MTL4CommandAllocator> alloc[3];
    id<MTL4CommandBuffer> cb[3];
    id<MTL4ArgumentTable> at[3];
    id<MTLBuffer> cbuf[3];
    id<MTLSharedEvent> cm_ev_obj;
    uint64_t cm_ev_val;
    int cm_need_gpu_wait;
} M4VerifyCtx;

static API_AVAILABLE(macos(26.0)) M4VerifyCtx g_m4;

static void waitM4PendingCommitCPU(void) {
    if (@available(macOS 26.0, *)) {
        if (g_m4.cm_ev_val > 0 && g_m4.cm_ev_obj != nil) {
            while (g_m4.cm_ev_obj.signaledValue < g_m4.cm_ev_val) {}
            g_m4.cm_ev_val = 0;
            g_m4.cm_need_gpu_wait = 0;
        }
    }
}

API_AVAILABLE(macos(26.0))
typedef struct {
    __unsafe_unretained id<MTL4ComputeCommandEncoder> e;
    __unsafe_unretained id<MTL4ArgumentTable> at;
    uint8_t *cp;
    uint64_t cgpu;
    uint32_t coff;
} M4Enc;

static API_AVAILABLE(macos(26.0)) inline void m4Buf(M4Enc *m, id<MTLBuffer> b, NSUInteger off, NSUInteger idx) {
    [m->at setAddress:(b.gpuAddress + (uint64_t)off) atIndex:idx];
}
static API_AVAILABLE(macos(26.0)) inline void m4Bytes(M4Enc *m, const void *src, size_t len, NSUInteger idx) {
    uint32_t o = (m->coff + 15u) & ~15u;
    memcpy(m->cp + o, src, len);
    [m->at setAddress:(m->cgpu + (uint64_t)o) atIndex:idx];
    m->coff = o + (uint32_t)len;
}
static API_AVAILABLE(macos(26.0)) inline void m4Bar(M4Enc *m) {
    [m->e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
}
static API_AVAILABLE(macos(26.0)) void m4AddBuf(id<MTLResidencySet> rs, id<MTLBuffer> b) {
    if (b) [rs addAllocation:b];
}
static API_AVAILABLE(macos(26.0)) void m4RemoveBuf(id<MTLResidencySet> rs, id<MTLBuffer> b) {
    if (b) [rs removeAllocation:b];
}
static API_AVAILABLE(macos(26.0)) void m4AddVQ(id<MTLResidencySet> rs, const VQProj *p) {
    m4AddBuf(rs, p->idx); m4AddBuf(rs, p->lut); m4AddBuf(rs, p->sc); m4AddBuf(rs, p->lra); m4AddBuf(rs, p->lrb);
}
static API_AVAILABLE(macos(26.0)) void m4AddI8(id<MTLResidencySet> rs, const I8Proj *p) {
    m4AddBuf(rs, p->w8); m4AddBuf(rs, p->sc); m4AddBuf(rs, p->lra); m4AddBuf(rs, p->lrb);
}
static API_AVAILABLE(macos(26.0)) void m4AddPipe(id<MTLResidencySet> rs, const PipeT *P) {
    if (!P) return;
    m4AddBuf(rs, P->h32); m4AddBuf(rs, P->h16); m4AddBuf(rs, P->hrot);
    m4AddBuf(rs, P->qkv_or_qg); m4AddBuf(rs, P->z_or_kp); m4AddBuf(rs, P->vp); m4AddBuf(rs, P->ab_out);
    m4AddBuf(rs, P->conv); m4AddBuf(rs, P->qh); m4AddBuf(rs, P->qkh); m4AddBuf(rs, P->vh);
    m4AddBuf(rs, P->beta); m4AddBuf(rs, P->dec16); m4AddBuf(rs, P->o_raw); m4AddBuf(rs, P->on); m4AddBuf(rs, P->orot);
    for (int s = 0; s < 3; s++) { m4AddBuf(rs, P->part[s]); m4AddBuf(rs, P->tr32[s]); m4AddBuf(rs, P->tr16[s]); }
    m4AddBuf(rs, P->Q8); m4AddBuf(rs, P->QS); m4AddBuf(rs, P->OP); m4AddBuf(rs, P->MP); m4AddBuf(rs, P->LP);
    m4AddBuf(rs, P->cs); m4AddBuf(rs, P->dummy); m4AddBuf(rs, P->dec_inv);
    m4AddBuf(rs, P->ffn_g32); m4AddBuf(rs, P->ffn_u32); m4AddBuf(rs, P->ffn_a32);
    m4AddBuf(rs, P->ffn_arot); m4AddBuf(rs, P->ffn_y16); m4AddBuf(rs, P->ka_buf);
}

// ---- Multi-Slot Resident State + Local 'system' Snapshot (C=1/2/4 TP2 Continuous Batching) -------------------------
typedef struct {
    uint32_t Lmax;
    int last_T;
    id<MTLBuffer> gdn_CS[TP2_NLAYERS];
    id<MTLBuffer> gdn_S[TP2_NLAYERS];
    id<MTLBuffer> gdn_pqkv[TP2_NLAYERS];
    id<MTLBuffer> gdn_pkh[TP2_NLAYERS];
    id<MTLBuffer> gdn_pdec[TP2_NLAYERS];
    id<MTLBuffer> gdn_pkh_alt[TP2_NLAYERS];
    id<MTLBuffer> gdn_pdec_alt[TP2_NLAYERS];
    id<MTLBuffer> gdn_pU[TP2_NLAYERS];
    id<MTLBuffer> K8[TP2_NLAYERS];
    id<MTLBuffer> KS[TP2_NLAYERS];
    id<MTLBuffer> V8[TP2_NLAYERS];
    id<MTLBuffer> VS[TP2_NLAYERS];
    id<MTLBuffer> Vf[TP2_NLAYERS];
    id<MTLBuffer> d_ring_K[5];
    id<MTLBuffer> d_ring_V[5];
    int64_t d_slot_pos[2048];
    uint16_t *d_last_taps; // [TP2_MAX_T, 12800] fp16
} Tp2Slot;

typedef struct {
    int valid;
    uint32_t pos;
    uint64_t lru_seq;
    uint8_t *gdn_CS[TP2_NLAYERS];
    uint8_t *gdn_S[TP2_NLAYERS];
    int has_draft;
    uint8_t *d_ring_K[5];
    uint8_t *d_ring_V[5];
    int64_t d_slot_pos[2048];
} Tp2SysSnap;

#define TP2_MAX_SYS_SNAPS 8
static int g_num_slots = 1;
static uint32_t g_max_slot_lmax = 98304u;
static int g_active_slot = 0;
static Tp2Slot g_slots[TP2_MAX_SLOTS];
static Tp2SysSnap g_sys_snaps[TP2_MAX_SYS_SNAPS];
static uint64_t g_sys_snap_seq = 0;

static void initSlots(id<MTLDevice> dev, Rank64 *R) {
    memset((void *)g_slots, 0, sizeof g_slots);
    memset((void *)g_sys_snaps, 0, sizeof g_sys_snaps);
    g_sys_snap_seq = 0;
    g_active_slot = 0;
    // Slot 0 wraps the buffers allocated by loadRank64 + loadGpuDrafter
    Tp2Slot *S0 = &g_slots[0];
    S0->Lmax = R->Lmax;
    S0->last_T = R->T;
    for (int i = 0; i < R->n_layers; i++) {
        if (!R->L[i].is_attn) {
            S0->gdn_CS[i]   = R->L[i].CS;
            S0->gdn_S[i]    = R->L[i].S;
            S0->gdn_pqkv[i] = R->L[i].pend_qkv;
            S0->gdn_pkh[i]  = R->L[i].pend_kh;
            S0->gdn_pdec[i] = R->L[i].pend_dec;
            S0->gdn_pkh_alt[i]  = allocBuf(dev, 8u * (size_t)R->T * 128u * 4u);
            S0->gdn_pdec_alt[i] = allocBuf(dev, 24u * (size_t)R->T * 4u);
            S0->gdn_pU[i]   = R->L[i].pend_U;
        } else {
            S0->K8[i] = R->L[i].K8;
            S0->KS[i] = R->L[i].KS;
            S0->V8[i] = R->L[i].V8;
            S0->VS[i] = R->L[i].VS;
            S0->Vf[i] = R->L[i].Vf;
        }
    }
    if (g_gd.ready) {
        for (int l = 0; l < 5; l++) {
            S0->d_ring_K[l] = g_gd.L[l].ring_K;
            S0->d_ring_V[l] = g_gd.L[l].ring_V;
        }
        memcpy(S0->d_slot_pos, g_gd.slot_pos, sizeof(S0->d_slot_pos));
        S0->d_last_taps = g_gd.last_taps_rank;
    }
    for (int s = 1; s < g_num_slots; s++) {
        Tp2Slot *Ss = &g_slots[s];
        Ss->Lmax = 0u; // dynamic lazy KV allocation via ensureSlotKv!
        Ss->last_T = R->T;
        for (int i = 0; i < R->n_layers; i++) {
            if (!R->L[i].is_attn) {
                Ss->gdn_CS[i]   = allocBuf(dev, 3u * 5120u * 4u);
                Ss->gdn_S[i]    = allocBuf(dev, 24u * 128u * 128u * 2u);
                Ss->gdn_pqkv[i] = allocBuf(dev, 5120u * (size_t)R->T * 4u);
                Ss->gdn_pkh[i]  = allocBuf(dev, 8u * (size_t)R->T * 128u * 4u);
                Ss->gdn_pdec[i] = allocBuf(dev, 24u * (size_t)R->T * 4u);
                Ss->gdn_pkh_alt[i]  = allocBuf(dev, 8u * (size_t)R->T * 128u * 4u);
                Ss->gdn_pdec_alt[i] = allocBuf(dev, 24u * (size_t)R->T * 4u);
                Ss->gdn_pU[i]   = allocBuf(dev, 24u * (size_t)R->T * 128u * 4u);
            }
        }
        if (g_gd.ready) {
            for (int l = 0; l < 5; l++) {
                Ss->d_ring_K[l] = allocBuf(dev, (size_t)4 * 2056u * 128u * 2u);
                Ss->d_ring_V[l] = allocBuf(dev, (size_t)4 * 2056u * 128u * 2u);
            }
            for (int k = 0; k < 2048; k++) Ss->d_slot_pos[k] = -1;
            if (posix_memalign((void **)&Ss->d_last_taps, 64, (size_t)TP2_MAX_T * 12800u * 2u) != 0) die("alloc slot d_last_taps");
            memset(Ss->d_last_taps, 0, (size_t)TP2_MAX_T * 12800u * 2u);
        }
    }
    if (g_num_slots > 1) {
        printf("WORKER R%d: Multi-slot resident pool initialized: %d slots (slot0 Lmax=%u, max_slot_lmax=%u, lazy KV for slots 1..%d)\n",
               R->rank, g_num_slots, S0->Lmax, g_max_slot_lmax, g_num_slots - 1);
        fflush(stdout);
    }
}

static void initM4Verify(id<MTLDevice> dev, Rank64 *R, PipeT *P, PipeT *P8, PipeT *P32,
                         id<MTLBuffer> xbuf, id<MTLBuffer> mix_send,
                         id<MTLBuffer> xbuf64, id<MTLBuffer> mix_send64) {
    if (!g_use_mtl4) return;
    if (@available(macOS 26.0, *)) {
        NSError *err = nil;
        g_m4.q4 = [dev newMTL4CommandQueue];
        if (!g_m4.q4) return;
        MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 8192;
        g_m4.rs = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!g_m4.rs) { fprintf(stderr, "MTL4 residencySet err: %s\n", err.localizedDescription.UTF8String); return; }
        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 16;
        for (int s = 0; s < 3; s++) {
            g_m4.alloc[s] = [dev newCommandAllocator];
            g_m4.cb[s]    = [dev newCommandBuffer];
            g_m4.at[s]    = [dev newArgumentTableWithDescriptor:atd error:&err];
            g_m4.cbuf[s]  = allocBuf(dev, 65536);
            m4AddBuf(g_m4.rs, g_m4.cbuf[s]);
        }
        m4AddBuf(g_m4.rs, xbuf);
        m4AddBuf(g_m4.rs, mix_send);
        if (xbuf64)     m4AddBuf(g_m4.rs, xbuf64);
        if (mix_send64) m4AddBuf(g_m4.rs, mix_send64);
        m4AddPipe(g_m4.rs, P);
        m4AddPipe(g_m4.rs, P8);
        if (P32) m4AddPipe(g_m4.rs, P32);
        for (int i = 0; i < R->n_layers; i++) {
            LayerGPU *L = &R->L[i];
            m4AddBuf(g_m4.rs, L->ln1); m4AddBuf(g_m4.rs, L->ln2);
            m4AddBuf(g_m4.rs, L->rot_in); m4AddBuf(g_m4.rs, L->rot_out);
            m4AddBuf(g_m4.rs, L->rot_mlp_in); m4AddBuf(g_m4.rs, L->rot_mlp_mid_gpu);
            m4AddVQ(g_m4.rs, &L->ffn_g); m4AddVQ(g_m4.rs, &L->ffn_u); m4AddVQ(g_m4.rs, &L->ffn_d);
            if (!L->is_attn) {
                m4AddVQ(g_m4.rs, &L->qkv); m4AddVQ(g_m4.rs, &L->z); m4AddVQ(g_m4.rs, &L->out);
                m4AddBuf(g_m4.rs, L->ab); m4AddBuf(g_m4.rs, L->cw); m4AddBuf(g_m4.rs, L->dt);
                m4AddBuf(g_m4.rs, L->nega); m4AddBuf(g_m4.rs, L->nw);
                for (int s = 0; s < g_num_slots; s++) {
                    m4AddBuf(g_m4.rs, g_slots[s].gdn_CS[i]); m4AddBuf(g_m4.rs, g_slots[s].gdn_S[i]);
                    m4AddBuf(g_m4.rs, g_slots[s].gdn_pqkv[i]); m4AddBuf(g_m4.rs, g_slots[s].gdn_pkh[i]);
                    m4AddBuf(g_m4.rs, g_slots[s].gdn_pdec[i]); m4AddBuf(g_m4.rs, g_slots[s].gdn_pU[i]);
                    m4AddBuf(g_m4.rs, g_slots[s].gdn_pkh_alt[i]); m4AddBuf(g_m4.rs, g_slots[s].gdn_pdec_alt[i]);
                }
            } else {
                m4AddVQ(g_m4.rs, &L->q); m4AddVQ(g_m4.rs, &L->o);
                m4AddI8(g_m4.rs, &L->k); m4AddI8(g_m4.rs, &L->v);
                m4AddBuf(g_m4.rs, L->qn); m4AddBuf(g_m4.rs, L->kn);
                for (int s = 0; s < g_num_slots; s++) {
                    m4AddBuf(g_m4.rs, g_slots[s].K8[i]); m4AddBuf(g_m4.rs, g_slots[s].KS[i]);
                    m4AddBuf(g_m4.rs, g_slots[s].V8[i]); m4AddBuf(g_m4.rs, g_slots[s].VS[i]); m4AddBuf(g_m4.rs, g_slots[s].Vf[i]);
                }
            }
        }
        if (g_gd.ready) {
            m4AddBuf(g_m4.rs, g_gd.hidden_norm); m4AddBuf(g_m4.rs, g_gd.final_norm);
            m4AddBuf(g_m4.rs, g_gd.head_nw); m4AddBuf(g_m4.rs, g_gd.mask_emb); m4AddBuf(g_m4.rs, g_gd.sel_hp);
            m4AddBuf(g_m4.rs, g_gd.fc.idx); m4AddBuf(g_m4.rs, g_gd.fc.lut); m4AddBuf(g_m4.rs, g_gd.fc.sc);
            for (int l = 0; l < 5; l++) {
                DLayer *D = &g_gd.L[l];
                m4AddBuf(g_m4.rs, D->in_ln); m4AddBuf(g_m4.rs, D->post_ln);
                m4AddBuf(g_m4.rs, D->qn); m4AddBuf(g_m4.rs, D->kn);
                m4AddBuf(g_m4.rs, D->abase); m4AddBuf(g_m4.rs, D->mbase);
                m4AddBuf(g_m4.rs, D->akp.w8); m4AddBuf(g_m4.rs, D->akp.sc);
                m4AddBuf(g_m4.rs, D->mkp.w8); m4AddBuf(g_m4.rs, D->mkp.sc);
                DLut4 *ls[7] = {&D->q, &D->k, &D->v, &D->o, &D->gate, &D->up, &D->down};
                for (int k = 0; k < 7; k++) { m4AddBuf(g_m4.rs, ls[k]->idx); m4AddBuf(g_m4.rs, ls[k]->lut); m4AddBuf(g_m4.rs, ls[k]->sc); }
                for (int s = 0; s < g_num_slots; s++) {
                    m4AddBuf(g_m4.rs, g_slots[s].d_ring_K[l]); m4AddBuf(g_m4.rs, g_slots[s].d_ring_V[l]);
                }
            }
            m4AddBuf(g_m4.rs, g_gd.x32); m4AddBuf(g_m4.rs, g_gd.n16); m4AddBuf(g_m4.rs, g_gd.g0_16);
            m4AddBuf(g_m4.rs, g_gd.dyn32); m4AddBuf(g_m4.rs, g_gd.q32); m4AddBuf(g_m4.rs, g_gd.k32); m4AddBuf(g_m4.rs, g_gd.v32);
            m4AddBuf(g_m4.rs, g_gd.pre_k32); m4AddBuf(g_m4.rs, g_gd.pre_v32);
            m4AddBuf(g_m4.rs, g_gd.Q16); m4AddBuf(g_m4.rs, g_gd.attn_out16); m4AddBuf(g_m4.rs, g_gd.y16);
            m4AddBuf(g_m4.rs, g_gd.ffn_g32); m4AddBuf(g_m4.rs, g_gd.ffn_u32); m4AddBuf(g_m4.rs, g_gd.ffn_a16);
            m4AddBuf(g_m4.rs, g_gd.OP); m4AddBuf(g_m4.rs, g_gd.MP); m4AddBuf(g_m4.rs, g_gd.LP);
            m4AddBuf(g_m4.rs, g_gd.vis); m4AddBuf(g_m4.rs, g_gd.qcs); m4AddBuf(g_m4.rs, g_gd.ccs);
            m4AddBuf(g_m4.rs, g_gd.feat16); m4AddBuf(g_m4.rs, g_gd.fused32); m4AddBuf(g_m4.rs, g_gd.fused16);
            m4AddBuf(g_m4.rs, g_gd.x_norm16); m4AddBuf(g_m4.rs, g_gd.hx16);
            m4AddBuf(g_m4.rs, g_gd.r_out); m4AddBuf(g_m4.rs, g_gd.hp_out); m4AddBuf(g_m4.rs, g_gd.part_ss); m4AddBuf(g_m4.rs, g_gd.dummy);
            if (g_gd.b_ready) {
                m4AddBuf(g_m4.rs, g_gd.bx32); m4AddBuf(g_m4.rs, g_gd.bn16); m4AddBuf(g_m4.rs, g_gd.bg0_16);
                m4AddBuf(g_m4.rs, g_gd.bdyn32); m4AddBuf(g_m4.rs, g_gd.bq32); m4AddBuf(g_m4.rs, g_gd.bk32); m4AddBuf(g_m4.rs, g_gd.bv32);
                m4AddBuf(g_m4.rs, g_gd.battn_out16); m4AddBuf(g_m4.rs, g_gd.by16);
                m4AddBuf(g_m4.rs, g_gd.bffn_g32); m4AddBuf(g_m4.rs, g_gd.bffn_u32); m4AddBuf(g_m4.rs, g_gd.bffn_a16);
                m4AddBuf(g_m4.rs, g_gd.bx_norm16); m4AddBuf(g_m4.rs, g_gd.bhx16); m4AddBuf(g_m4.rs, g_gd.br_out);
                m4AddBuf(g_m4.rs, g_gd.bhp_out); m4AddBuf(g_m4.rs, g_gd.bpart_ss);
                for (int b = 0; b < 4; b++) {
                    m4AddBuf(g_m4.rs, g_gd.bQ16[b]); m4AddBuf(g_m4.rs, g_gd.bOP[b]);
                    m4AddBuf(g_m4.rs, g_gd.bMP[b]); m4AddBuf(g_m4.rs, g_gd.bLP[b]);
                    m4AddBuf(g_m4.rs, g_gd.bvis[b]); m4AddBuf(g_m4.rs, g_gd.bqcs[b]); m4AddBuf(g_m4.rs, g_gd.bccs[b]);
                }
            }
        }
        [g_m4.rs commit];
        [g_m4.q4 addResidencySet:g_m4.rs];
        g_m4.ready = 1;
        printf("WORKER R%d: Metal 4 MTL4CommandQueue + static MTLResidencySet READY for runVerify64 (slots=%d)!\n", R->rank, g_num_slots);
        fflush(stdout);
    }
}

static API_AVAILABLE(macos(26.0)) void m4Dense1(M4Enc *m, PipeT *P, int s, id<MTLBuffer> W, id<MTLBuffer> x, uint32_t O, uint32_t K, uint32_t splits) {
    uint32_t chunk = K / splits, k0 = 0u;
    if (P->T <= 32 && P->dsk_sg1 && (O % 16u) == 0u) {
        [m->e setComputePipelineState:P->dsk_sg1];
        m4Buf(m, W, 0, 0); m4Buf(m, x, 0, 1); m4Buf(m, P->part[s], 0, 2);
        m4Bytes(m, &O, 4, 3); m4Bytes(m, &K, 4, 4); m4Bytes(m, &chunk, 4, 5);
        m4Bytes(m, &K, 4, 6); m4Bytes(m, &k0, 4, 7);
        [m->e dispatchThreadgroups:MTLSizeMake(O / 16u, splits, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    [m->e setComputePipelineState:P->dsk];
    m4Buf(m, W, 0, 0); m4Buf(m, x, 0, 1); m4Buf(m, P->part[s], 0, 2);
    m4Bytes(m, &O, 4, 3); m4Bytes(m, &K, 4, 4); m4Bytes(m, &chunk, 4, 5);
    m4Bytes(m, &K, 4, 6); m4Bytes(m, &k0, 4, 7);
    [m->e dispatchThreadgroups:MTLSizeMake(O / 32u, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static API_AVAILABLE(macos(26.0)) void m4Dense2(M4Enc *m, PipeT *P, int s, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t O, uint32_t splits, uint32_t wf16) {
    uint32_t n = O * (uint32_t)P->T;
    [m->e setComputePipelineState:P->skr];
    m4Buf(m, P->part[s], 0, 0); m4Buf(m, y32, 0, 1); m4Buf(m, y16, 0, 2);
    m4Bytes(m, &n, 4, 3); m4Bytes(m, &splits, 4, 4); m4Bytes(m, &wf16, 4, 5);
    [m->e dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
static API_AVAILABLE(macos(26.0)) void m4Dense1Pass(M4Enc *m, PipeT *P, id<MTLBuffer> W, id<MTLBuffer> x, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t O, uint32_t K, uint32_t wf16) {
    [m->e setComputePipelineState:P->dense_lr];
    m4Buf(m, W, 0, 0); m4Buf(m, x, 0, 1); m4Buf(m, y32, 0, 2); m4Buf(m, y16, 0, 3);
    m4Bytes(m, &O, 4, 4); m4Bytes(m, &K, 4, 5); m4Bytes(m, &wf16, 4, 6);
    [m->e dispatchThreadgroups:MTLSizeMake(O, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static API_AVAILABLE(macos(26.0)) void m4VQ2x16(M4Enc *m, PipeT *P, int s, VQProj *pr, id<MTLBuffer> x, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    if (P->T <= 32) {
        id<MTLComputePipelineState> p32 = nil;
        NSUInteger nth = 32;
        int want2 = ((g_mix_sg == 1 && pr->O <= 5120u) || g_mix_sg >= 2);
        if (P->T == 32 && g_t32_4sg == 2) {
            if (!pr->is_scalar && P->vq2x16_32) { p32 = P->vq2x16_32; nth = 32; }
            else if (pr->is_scalar && pr->is_tiled32 && P->lut4_32) { p32 = P->lut4_32; nth = 32; }
        } else if (!pr->is_scalar && P->vq2x16_32) {
            if (g_r20 && P->vq2x16_sg1_fr) { p32 = P->vq2x16_sg1_fr; nth = 32; } // 1-buf 2KB ws + tl[16] -> 15 TGs/core!
            else if (want2 && P->vq2x16_2sg) { p32 = P->vq2x16_2sg; nth = 64; }
            else p32 = P->vq2x16_32;
        } else if (pr->is_scalar && pr->is_tiled32 && P->lut4_32) {
            if (g_r20 && P->lut4_sg1_fr && P->lut4_2sg_fr) {
                if (pr->O <= 5120u && pr->K <= 3072u && !(P->T == 32 && g_t32_4sg == 1)) { p32 = P->lut4_2sg_fr; nth = 64; } // out / o: 127 GB/s!
                else { p32 = P->lut4_sg1_fr; nth = 32; }                                  // qkv / z / q: 140 GB/s T=8, 135 GB/s T=16!
            } else if (want2 && P->lut4_2sg) { p32 = P->lut4_2sg; nth = 64; }
            else if (P->T == 8) { p32 = P->lut4_32; nth = 32; }
            else if (P->T == 16 && g_mix_sg == 3) { p32 = P->lut4_32; nth = 32; }
        }
        if (p32) {
            [m->e setComputePipelineState:p32];
            m4Buf(m, pr->idx, 0, 0); m4Buf(m, pr->lut, 0, 1); m4Buf(m, pr->sc, 0, 2);
            m4Buf(m, x, 0, 3); m4Buf(m, pr->lra, 0, 4); m4Buf(m, P->tr16[s], 0, 5);
            m4Buf(m, y32, 0, 6); m4Buf(m, y16, 0, 7);
            m4Bytes(m, &pr->O, 4, 8); m4Bytes(m, &pr->K, 4, 9); m4Bytes(m, &pr->R_LR, 4, 10); m4Bytes(m, &wf16, 4, 11);
            [m->e dispatchThreadgroups:MTLSizeMake(pr->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
            return;
        }
    }
    id<MTLComputePipelineState> p64 = pr->is_scalar ? ((pr->is_tiled32 && P->lut4_t32) ? P->lut4_t32 : P->lut4) : P->vq2x16;
    [m->e setComputePipelineState:p64];
    m4Buf(m, pr->idx, 0, 0); m4Buf(m, pr->lut, 0, 1); m4Buf(m, pr->sc, 0, 2);
    m4Buf(m, x, 0, 3); m4Buf(m, pr->lra, 0, 4); m4Buf(m, P->tr16[s], 0, 5);
    m4Buf(m, y32, 0, 6); m4Buf(m, y16, 0, 7);
    m4Bytes(m, &pr->O, 4, 8); m4Bytes(m, &pr->K, 4, 9); m4Bytes(m, &pr->R_LR, 4, 10); m4Bytes(m, &wf16, 4, 11);
    [m->e dispatchThreadgroups:MTLSizeMake(pr->O / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static API_AVAILABLE(macos(26.0)) void m4VQ2x64(M4Enc *m, PipeT *P, int s, VQProj *pr, id<MTLBuffer> x, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    if (P->T <= 32 && pr->is_tiled32 && P->vq2x64_32) {
        if (P->T == 32 && g_t32_4sg == 2) {
            [m->e setComputePipelineState:P->vq2x64_32];
            m4Buf(m, pr->idx, 0, 0); m4Buf(m, pr->lut, 0, 1); m4Buf(m, pr->sc, 0, 2);
            m4Buf(m, x, 0, 3); m4Buf(m, pr->lra, 0, 4); m4Buf(m, P->tr16[s], 0, 5);
            m4Buf(m, y32, 0, 6); m4Buf(m, y16, 0, 7);
            m4Bytes(m, &pr->O, 4, 8); m4Bytes(m, &pr->K, 4, 9); m4Bytes(m, &pr->R_LR, 4, 10); m4Bytes(m, &wf16, 4, 11);
            [m->e dispatchThreadgroups:MTLSizeMake(pr->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        if (g_r20 && P->vq2x64_sg1_fr && P->vq2x64_4sg_fr) {
            int use_2sg = (pr->O <= 5120u && pr->K >= 8192u && !(P->T == 32 && g_t32_4sg == 1)); // FFN down: 2sg_tl (4.25 KB), gate+up: sg1_tl1 (2.25 KB)!
            [m->e setComputePipelineState:(use_2sg ? P->vq2x64_4sg_fr : P->vq2x64_sg1_fr)];
            m4Buf(m, pr->idx, 0, 0); m4Buf(m, pr->lut, 0, 1); m4Buf(m, pr->sc, 0, 2);
            m4Buf(m, x, 0, 3); m4Buf(m, pr->lra, 0, 4); m4Buf(m, P->tr16[s], 0, 5);
            m4Buf(m, y32, 0, 6); m4Buf(m, y16, 0, 7);
            m4Bytes(m, &pr->O, 4, 8); m4Bytes(m, &pr->K, 4, 9); m4Bytes(m, &pr->R_LR, 4, 10); m4Bytes(m, &wf16, 4, 11);
            [m->e dispatchThreadgroups:MTLSizeMake(pr->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(use_2sg ? 64u : 32u, 1, 1)];
            return;
        }
        int use_2sg = (P->vq2x64_2sg != nil && ((g_ffn_2sg == 1 && P->T == 16 && pr->O <= 5120u) || (g_ffn_2sg == 2 && pr->O <= 5120u) || g_ffn_2sg >= 3));
        [m->e setComputePipelineState:(use_2sg ? P->vq2x64_2sg : P->vq2x64_32)];
        m4Buf(m, pr->idx, 0, 0); m4Buf(m, pr->lut, 0, 1); m4Buf(m, pr->sc, 0, 2);
        m4Buf(m, x, 0, 3); m4Buf(m, pr->lra, 0, 4); m4Buf(m, P->tr16[s], 0, 5);
        m4Buf(m, y32, 0, 6); m4Buf(m, y16, 0, 7);
        m4Bytes(m, &pr->O, 4, 8); m4Bytes(m, &pr->K, 4, 9); m4Bytes(m, &pr->R_LR, 4, 10); m4Bytes(m, &wf16, 4, 11);
        [m->e dispatchThreadgroups:MTLSizeMake(pr->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(use_2sg ? 64u : 32u, 1, 1)];
        return;
    }
    uint32_t k0 = 0u;
    [m->e setComputePipelineState:P->vq2x64];
    m4Buf(m, pr->idx, 0, 0); m4Buf(m, pr->lut, 0, 1); m4Buf(m, pr->sc, 0, 2);
    m4Buf(m, x, 0, 3); m4Buf(m, pr->lra, 0, 4); m4Buf(m, P->tr16[s], 0, 5);
    m4Buf(m, y32, 0, 6); m4Buf(m, y16, 0, 7);
    m4Bytes(m, &pr->O, 4, 8); m4Bytes(m, &pr->K, 4, 9); m4Bytes(m, &pr->R_LR, 4, 10);
    m4Bytes(m, &wf16, 4, 11); m4Bytes(m, &pr->K, 4, 12); m4Bytes(m, &k0, 4, 13);
    [m->e dispatchThreadgroups:MTLSizeMake(pr->O / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static API_AVAILABLE(macos(26.0)) void m4I8(M4Enc *m, PipeT *P, int s, I8Proj *pr, id<MTLBuffer> x, id<MTLBuffer> y32) {
    [m->e setComputePipelineState:P->i8];
    m4Buf(m, pr->w8, 0, 0); m4Buf(m, pr->sc, 0, 1); m4Buf(m, x, 0, 2);
    m4Buf(m, pr->lra, 0, 3); m4Buf(m, P->tr16[s], 0, 4); m4Buf(m, y32, 0, 5);
    m4Bytes(m, &pr->O, 4, 6); m4Bytes(m, &pr->K, 4, 7); m4Bytes(m, &pr->R_LR, 4, 8);
    [m->e dispatchThreadgroups:MTLSizeMake(pr->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Round 20 fused-splitK-reduce dispatches (read P->part[s] directly, 0 m4Dense2, 0 extra m4Bar!)
static API_AVAILABLE(macos(26.0)) void m4VQ2x16FR(M4Enc *m, PipeT *P, int s, VQProj *pr, id<MTLBuffer> x,
                                                  id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16, uint32_t splits) {
    id<MTLComputePipelineState> pso = nil;
    NSUInteger nth = 32;
    if (!pr->is_scalar) {
        pso = P->vq2x16_sg1_fr; nth = 32;
    } else if (pr->is_tiled32) {
        if (pr->O <= 5120u && pr->K <= 3072u) { pso = P->lut4_2sg_fr; nth = 64; } // out / o (160 TGs!)
        else { pso = P->lut4_sg1_fr; nth = 32; }                                  // qkv / z / q (140 GB/s!)
    }
    [m->e setComputePipelineState:pso];
    m4Buf(m, pr->idx, 0, 0); m4Buf(m, pr->lut, 0, 1); m4Buf(m, pr->sc, 0, 2);
    m4Buf(m, x, 0, 3); m4Buf(m, pr->lra, 0, 4); m4Buf(m, P->part[s], 0, 5);
    m4Buf(m, y32, 0, 6); m4Buf(m, y16, 0, 7);
    m4Bytes(m, &pr->O, 4, 8); m4Bytes(m, &pr->K, 4, 9); m4Bytes(m, &pr->R_LR, 4, 10);
    m4Bytes(m, &wf16, 4, 11); m4Bytes(m, &splits, 4, 12);
    [m->e dispatchThreadgroups:MTLSizeMake(pr->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
}
static API_AVAILABLE(macos(26.0)) void m4VQ2x64FR(M4Enc *m, PipeT *P, int s, VQProj *pr, id<MTLBuffer> x,
                                                  id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16, uint32_t splits) {
    int use_4sg = (pr->O <= 5120u && pr->K >= 8192u && P->vq2x64_4sg_fr != nil); // FFN down: -3.2..-3.8 ms!
    [m->e setComputePipelineState:(use_4sg ? P->vq2x64_4sg_fr : P->vq2x64_sg1_fr)];
    m4Buf(m, pr->idx, 0, 0); m4Buf(m, pr->lut, 0, 1); m4Buf(m, pr->sc, 0, 2);
    m4Buf(m, x, 0, 3); m4Buf(m, pr->lra, 0, 4); m4Buf(m, P->part[s], 0, 5);
    m4Buf(m, y32, 0, 6); m4Buf(m, y16, 0, 7);
    m4Bytes(m, &pr->O, 4, 8); m4Bytes(m, &pr->K, 4, 9); m4Bytes(m, &pr->R_LR, 4, 10);
    m4Bytes(m, &wf16, 4, 11); m4Bytes(m, &splits, 4, 12);
    [m->e dispatchThreadgroups:MTLSizeMake(pr->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(use_4sg ? 128u : 32u, 1, 1)];
}
static API_AVAILABLE(macos(26.0)) void m4I8FR(M4Enc *m, PipeT *P, int s, I8Proj *pr, id<MTLBuffer> x, id<MTLBuffer> y32, uint32_t splits) {
    [m->e setComputePipelineState:P->i8_fr];
    m4Buf(m, pr->w8, 0, 0); m4Buf(m, pr->sc, 0, 1); m4Buf(m, x, 0, 2);
    m4Buf(m, pr->lra, 0, 3); m4Buf(m, P->part[s], 0, 4); m4Buf(m, y32, 0, 5);
    m4Bytes(m, &pr->O, 4, 6); m4Bytes(m, &pr->K, 4, 7); m4Bytes(m, &pr->R_LR, 4, 8); m4Bytes(m, &splits, 4, 9);
    [m->e dispatchThreadgroups:MTLSizeMake(pr->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

typedef struct {
    int valid;
    int T_cm;
    uint32_t p0;
    TreeGDNPrm tp;
} PendCommit;
typedef struct {
    int valid;
    int B;
    int sids[4];
    uint32_t p0[4];
    TreeGDNPrm tp[4];
} PendCommit4;
static PendCommit4 g_pend_cm4;
static int g_inline_cm4 = 1; // TP2_INLINE_CM4=1 (default): defer COMMIT_BATCH into next VERIFY_B4/B2 per-layer (L2-hot S + uncontended draft head!)

static PendCommit g_pend_cm;

static API_AVAILABLE(macos(26.0)) void encodeHalfMixerM4(M4Enc *m, PipeT *P, LayerGPU *L, uint32_t Lmax,
                                                         id<MTLBuffer> xbuf, id<MTLBuffer> out_f16,
                                                         uint32_t p0, const TreeGDNPrm *tp, const AttnPrm *ap_in,
                                                         int do_cm, PipeT *P_cm, uint32_t cm_p0, const TreeGDNPrm *cm_tp) {
    int T = P->T;
    float eps = 1e-6f;
    uint32_t wh16 = L->is_attn ? 0u : 1u;
    [m->e setComputePipelineState:P->dec_rfw];
    m4Buf(m, xbuf, 0, 0); m4Buf(m, L->ln1, 0, 1); m4Buf(m, L->rot_in, 0, 2);
    m4Buf(m, P->dec_inv, 0, 3); m4Buf(m, P->hrot, 0, 4); m4Buf(m, P->h16, 0, 5);
    m4Bytes(m, &wh16, 4, 6);
    [m->e dispatchThreadgroups:MTLSizeMake(5, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (do_cm && P_cm) {
        if (!L->is_attn) {
            [m->e setComputePipelineState:P_cm->g_conv_c];
            m4Buf(m, L->pend_qkv, 0, 0); m4Buf(m, L->CS, 0, 1);
            m4Bytes(m, cm_tp, sizeof(*cm_tp), 2);
            [m->e dispatchThreadgroups:MTLSizeMake((5120u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [m->e setComputePipelineState:P_cm->g_rec_c];
            m4Buf(m, L->pend_kh, 0, 0); m4Buf(m, L->pend_dec, 0, 1);
            m4Buf(m, L->pend_U, 0, 2); m4Buf(m, L->S, 0, 3);
            m4Bytes(m, cm_tp, sizeof(*cm_tp), 4);
            [m->e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            uint32_t lm_cm = Lmax;
            [m->e setComputePipelineState:P_cm->a_comp];
            m4Buf(m, L->K8, 0, 0); m4Buf(m, L->KS, 0, 1);
            m4Buf(m, L->V8, 0, 2); m4Buf(m, L->VS, 0, 3);
            m4Bytes(m, cm_tp, sizeof(*cm_tp), 4);
            m4Bytes(m, &cm_p0, 4, 5); m4Bytes(m, &lm_cm, 4, 6);
            m4Buf(m, L->Vf, 0, 7);
            [m->e dispatchThreadgroups:MTLSizeMake(256, 2, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }
    m4Bar(m);

    int use_1p = (g_dense_1p && P->dense_lr && T == 8);
    int use_r20 = 0; // fused part-reduce regressed L2 traffic; m4VQ2x16/m4VQ2x64 directly use R20 _c kernels with tr16!
    if (!L->is_attn) {
        int can_fr_q = (use_r20 && L->qkv.R_LR <= 64u && L->z.R_LR <= 64u && (!L->qkv.is_scalar || L->qkv.is_tiled32) && (!L->z.is_scalar || L->z.is_tiled32));
        if (can_fr_q) {
            uint32_t sp8 = 8u;
            m4Dense1(m, P, 0, L->qkv.lrb, P->hrot, L->qkv.R_LR, TP2_HID, sp8);
            m4Dense1(m, P, 1, L->z.lrb,   P->hrot, L->z.R_LR,   TP2_HID, sp8);
            m4Dense1(m, P, 2, L->ab,      P->h16,  64,          TP2_HID, sp8);
            m4Bar(m);
            [m->e setComputePipelineState:P->g_gates_fr];
            m4Buf(m, P->part[2], 0, 0); m4Buf(m, L->dt, 0, 1); m4Buf(m, L->nega, 0, 2);
            m4Buf(m, P->beta, 0, 3); m4Buf(m, L->pend_dec, 0, 4); m4Bytes(m, &sp8, 4, 5);
            [m->e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(24, T, 1)];
            m4VQ2x16FR(m, P, 0, &L->qkv, P->hrot, L->pend_qkv, P->dummy, 0, sp8);
            m4VQ2x16FR(m, P, 1, &L->z,   P->hrot, P->z_or_kp,  P->dummy, 0, sp8);
            m4Bar(m);
        } else {
            if (use_1p) {
                m4Dense1Pass(m, P, L->qkv.lrb, P->hrot, P->tr32[0], P->tr16[0], L->qkv.R_LR, TP2_HID, 1);
                m4Dense1Pass(m, P, L->z.lrb,   P->hrot, P->tr32[1], P->tr16[1], L->z.R_LR,   TP2_HID, 1);
                m4Dense1Pass(m, P, L->ab,      P->h16,  P->ab_out,  P->dummy,   64,          TP2_HID, 0);
                m4Bar(m);
            } else {
                m4Dense1(m, P, 0, L->qkv.lrb, P->hrot, L->qkv.R_LR, TP2_HID, 8);
                m4Dense1(m, P, 1, L->z.lrb,   P->hrot, L->z.R_LR,   TP2_HID, 8);
                m4Dense1(m, P, 2, L->ab,      P->h16,  64,          TP2_HID, 8);
                m4Bar(m);
                m4Dense2(m, P, 0, P->tr32[0], P->tr16[0], L->qkv.R_LR, 8, 1);
                m4Dense2(m, P, 1, P->tr32[1], P->tr16[1], L->z.R_LR,   8, 1);
                if (g_r20 && P->g_gates_fr) {
                    uint32_t sp8 = 8u;
                    [m->e setComputePipelineState:P->g_gates_fr];
                    m4Buf(m, P->part[2], 0, 0); m4Buf(m, L->dt, 0, 1); m4Buf(m, L->nega, 0, 2);
                    m4Buf(m, P->beta, 0, 3); m4Buf(m, L->pend_dec, 0, 4); m4Bytes(m, &sp8, 4, 5);
                    [m->e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(24, T, 1)];
                    m4Bar(m);
                } else {
                    m4Dense2(m, P, 2, P->ab_out,  P->dummy,   64,          8, 0);
                    m4Bar(m);
                    [m->e setComputePipelineState:P->g_gates];
                    m4Buf(m, P->ab_out, 0, 0); m4Buf(m, L->dt, 0, 1); m4Buf(m, L->nega, 0, 2);
                    m4Buf(m, P->beta, 0, 3); m4Buf(m, L->pend_dec, 0, 4);
                    [m->e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(24, T, 1)];
                }
            }
            if (use_1p) {
                [m->e setComputePipelineState:P->g_gates];
                m4Buf(m, P->ab_out, 0, 0); m4Buf(m, L->dt, 0, 1); m4Buf(m, L->nega, 0, 2);
                m4Buf(m, P->beta, 0, 3); m4Buf(m, L->pend_dec, 0, 4);
                [m->e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(24, T, 1)];
            }

            m4VQ2x16(m, P, 0, &L->qkv, P->hrot, L->pend_qkv, P->dummy, 0);
            m4VQ2x16(m, P, 1, &L->z,   P->hrot, P->z_or_kp,  P->dummy, 0);
            m4Bar(m);
        }

        [m->e setComputePipelineState:P->g_conv_qkv];
        m4Buf(m, L->pend_qkv, 0, 0); m4Buf(m, L->CS, 0, 1); m4Buf(m, L->cw, 0, 2);
        m4Buf(m, P->qh, 0, 3); m4Buf(m, L->pend_kh, 0, 4); m4Buf(m, P->vh, 0, 5);
        m4Buf(m, P->qkh, 0, 6); m4Bytes(m, tp, sizeof(*tp), 7);
        [m->e dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        m4Bar(m);

        [m->e setComputePipelineState:P->g_rec_qkh];
        m4Buf(m, P->qkh, 0, 0); m4Buf(m, P->vh, 0, 1); m4Buf(m, L->pend_dec, 0, 2); m4Buf(m, P->beta, 0, 3);
        m4Buf(m, L->S, 0, 4); m4Buf(m, P->o_raw, 0, 5); m4Buf(m, L->pend_U, 0, 6);
        m4Bytes(m, tp, sizeof(*tp), 7);
        [m->e dispatchThreadgroups:MTLSizeMake(24, 2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        m4Bar(m);

        [m->e setComputePipelineState:P->dec_gnfw];
        m4Buf(m, P->o_raw, 0, 0); m4Buf(m, P->z_or_kp, 0, 1); m4Buf(m, L->nw, 0, 2);
        m4Buf(m, L->rot_out, 0, 3); m4Buf(m, P->orot, 0, 4); m4Bytes(m, &eps, 4, 5);
        [m->e dispatchThreadgroups:MTLSizeMake(3, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);

        if (use_r20 && L->out.R_LR <= 64u && (!L->out.is_scalar || L->out.is_tiled32)) {
            m4Dense1(m, P, 0, L->out.lrb, P->orot, L->out.R_LR, 3072, 6);
            m4Bar(m);
            m4VQ2x16FR(m, P, 0, &L->out, P->orot, P->dummy, out_f16, 1, 6u);
        } else {
            if (use_1p) {
                m4Dense1Pass(m, P, L->out.lrb, P->orot, P->tr32[0], P->tr16[0], L->out.R_LR, 3072, 1);
                m4Bar(m);
            } else {
                m4Dense1(m, P, 0, L->out.lrb, P->orot, L->out.R_LR, 3072, 6);
                m4Bar(m);
                m4Dense2(m, P, 0, P->tr32[0], P->tr16[0], L->out.R_LR, 6, 1);
                m4Bar(m);
            }
            m4VQ2x16(m, P, 0, &L->out, P->orot, P->dummy, out_f16, 1);
        }
    } else {
        if (use_r20 && L->q.R_LR <= 64u && L->k.R_LR <= 64u && L->v.R_LR <= 64u && (!L->q.is_scalar || L->q.is_tiled32)) {
            m4Dense1(m, P, 0, L->q.lrb, P->hrot, L->q.R_LR, TP2_HID, 8);
            m4Dense1(m, P, 1, L->k.lrb, P->hrot, L->k.R_LR, TP2_HID, 8);
            m4Dense1(m, P, 2, L->v.lrb, P->hrot, L->v.R_LR, TP2_HID, 8);
            m4Bar(m);
            m4VQ2x16FR(m, P, 0, &L->q, P->hrot, P->qkv_or_qg, P->dummy, 0, 8u);
            m4I8FR(m, P, 1, &L->k, P->hrot, P->z_or_kp, 8u);
            m4I8FR(m, P, 2, &L->v, P->hrot, P->vp, 8u);
            m4Bar(m);
        } else {
            if (use_1p) {
                m4Dense1Pass(m, P, L->q.lrb, P->hrot, P->tr32[0], P->tr16[0], L->q.R_LR, TP2_HID, 1);
                m4Dense1Pass(m, P, L->k.lrb, P->hrot, P->tr32[1], P->tr16[1], L->k.R_LR, TP2_HID, 1);
                m4Dense1Pass(m, P, L->v.lrb, P->hrot, P->tr32[2], P->tr16[2], L->v.R_LR, TP2_HID, 1);
                m4Bar(m);
            } else {
                m4Dense1(m, P, 0, L->q.lrb, P->hrot, L->q.R_LR, TP2_HID, 8);
                m4Dense1(m, P, 1, L->k.lrb, P->hrot, L->k.R_LR, TP2_HID, 8);
                m4Dense1(m, P, 2, L->v.lrb, P->hrot, L->v.R_LR, TP2_HID, 8);
                m4Bar(m);
                m4Dense2(m, P, 0, P->tr32[0], P->tr16[0], L->q.R_LR, 8, 1);
                m4Dense2(m, P, 1, P->tr32[1], P->tr16[1], L->k.R_LR, 8, 1);
                m4Dense2(m, P, 2, P->tr32[2], P->tr16[2], L->v.R_LR, 8, 1);
                m4Bar(m);
            }
            m4VQ2x16(m, P, 0, &L->q, P->hrot, P->qkv_or_qg, P->dummy, 0);
            m4I8(m, P, 1, &L->k, P->hrot, P->z_or_kp);
            m4I8(m, P, 2, &L->v, P->hrot, P->vp);
            m4Bar(m);
        }

        uint32_t lm = Lmax;
        [m->e setComputePipelineState:P->a_prep];
        m4Buf(m, P->qkv_or_qg, 0, 0); m4Buf(m, P->z_or_kp, 0, 1); m4Buf(m, P->vp, 0, 2);
        m4Buf(m, L->qn, 0, 3); m4Buf(m, L->kn, 0, 4); m4Buf(m, P->cs, 0, 5);
        m4Buf(m, P->Q8, 0, 6); m4Buf(m, P->QS, 0, 7);
        m4Buf(m, L->K8, 0, 8); m4Buf(m, L->KS, 0, 9); m4Buf(m, L->V8, 0, 10); m4Buf(m, L->VS, 0, 11);
        m4Bytes(m, &p0, 4, 12); m4Bytes(m, &lm, 4, 13); m4Bytes(m, &eps, 4, 14);
        m4Buf(m, L->Vf, 0, 15);
        [m->e dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);

        AttnPrm ap = *ap_in;
        uint32_t n = p0 + (uint32_t)T;
        uint32_t ck = (n <= 1024) ? 256 : ((n <= 4096) ? 512 : ((n <= 16384) ? 2048 : 4096));
        uint32_t nc = (n + ck - 1) / ck;
        ap.n = n; ap.p0 = p0; ap.ck = ck; ap.nc = nc; ap.Lmax = Lmax;
        uint32_t qsp = (uint32_t)(6 * T) / 16;

        [m->e setComputePipelineState:P->a_attn];
        m4Buf(m, P->Q8, 0, 0); m4Buf(m, P->QS, 0, 1); m4Buf(m, L->K8, 0, 2); m4Buf(m, L->KS, 0, 3);
        m4Buf(m, L->V8, 0, 4); m4Buf(m, L->VS, 0, 5); m4Buf(m, P->OP, 0, 6); m4Buf(m, P->MP, 0, 7); m4Buf(m, P->LP, 0, 8);
        m4Bytes(m, &ap, sizeof(ap), 9);
        [m->e dispatchThreadgroups:MTLSizeMake(nc, qsp, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        m4Bar(m);

        [m->e setComputePipelineState:P->a_comb];
        m4Buf(m, P->OP, 0, 0); m4Buf(m, P->MP, 0, 1); m4Buf(m, P->LP, 0, 2);
        m4Buf(m, P->qkv_or_qg, 0, 3); m4Buf(m, P->on, 0, 4); m4Bytes(m, &ap, sizeof(ap), 5);
        [m->e dispatchThreadgroups:MTLSizeMake(16, 6 * T, 2) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        m4Bar(m);

        [m->e setComputePipelineState:P->dec_fwk];
        m4Buf(m, P->on, 0, 0); m4Buf(m, L->rot_out, 0, 1); m4Buf(m, P->orot, 0, 2);
        [m->e dispatchThreadgroups:MTLSizeMake(3, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);

        if (use_r20 && L->o.R_LR <= 64u && (!L->o.is_scalar || L->o.is_tiled32)) {
            m4Dense1(m, P, 0, L->o.lrb, P->orot, L->o.R_LR, 3072, 6);
            m4Bar(m);
            m4VQ2x16FR(m, P, 0, &L->o, P->orot, P->dummy, out_f16, 1, 6u);
        } else {
            if (use_1p) {
                m4Dense1Pass(m, P, L->o.lrb, P->orot, P->tr32[0], P->tr16[0], L->o.R_LR, 3072, 1);
                m4Bar(m);
            } else {
                m4Dense1(m, P, 0, L->o.lrb, P->orot, L->o.R_LR, 3072, 6);
                m4Bar(m);
                m4Dense2(m, P, 0, P->tr32[0], P->tr16[0], L->o.R_LR, 6, 1);
                m4Bar(m);
            }
            m4VQ2x16(m, P, 0, &L->o, P->orot, P->dummy, out_f16, 1);
        }
    }
}

typedef struct {
    uint32_t p0, Lmax, t_off;
    float eps;
} AttnPrepB2Prm;

static API_AVAILABLE(macos(26.0)) void encodeHalfMixerBatch2M4(
    M4Enc *m, PipeT *P, PipeT *P8, LayerGPU *L, int layer_i,
    Tp2Slot *SA, Tp2Slot *SB, id<MTLBuffer> xbuf, id<MTLBuffer> out_f16,
    uint32_t p0A, const TreeGDNPrm *tpA, const AttnPrm *apA_in,
    uint32_t p0B, const TreeGDNPrm *tpB, const AttnPrm *apB_in,
    const PendCommit4 *cm4)
{
    float eps = 1e-6f;
    uint32_t wh16 = L->is_attn ? 0u : 1u;
    [m->e setComputePipelineState:P->dec_rfw];
    m4Buf(m, xbuf, 0, 0); m4Buf(m, L->ln1, 0, 1); m4Buf(m, L->rot_in, 0, 2);
    m4Buf(m, P->dec_inv, 0, 3); m4Buf(m, P->hrot, 0, 4); m4Buf(m, P->h16, 0, 5);
    m4Bytes(m, &wh16, 4, 6);
    [m->e dispatchThreadgroups:MTLSizeMake(5, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    int cm_idx[2] = {-1, -1};
    int cm_used[4] = {0, 0, 0, 0};
    if (cm4 && cm4->valid && P8) {
        if (!L->is_attn && P8->g_rec_cm_qkh_b2) {
            for (int cb = 0; cb < cm4->B; cb++) {
                Tp2Slot *CS = &g_slots[cm4->sids[cb]];
                if (CS == SA && cm_idx[0] < 0) { cm_idx[0] = cb; cm_used[cb] = 1; }
                else if (CS == SB && cm_idx[1] < 0) { cm_idx[1] = cb; cm_used[cb] = 1; }
            }
        }
        for (int cb = 0; cb < cm4->B; cb++) {
            Tp2Slot *CS = &g_slots[cm4->sids[cb]];
            if (!L->is_attn) {
                [m->e setComputePipelineState:P8->g_conv_c];
                m4Buf(m, CS->gdn_pqkv[layer_i], 0, 0); m4Buf(m, CS->gdn_CS[layer_i], 0, 1);
                m4Bytes(m, &cm4->tp[cb], sizeof(TreeGDNPrm), 2);
                [m->e dispatchThreadgroups:MTLSizeMake((5120u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (!cm_used[cb]) {
                    [m->e setComputePipelineState:P8->g_rec_c];
                    m4Buf(m, CS->gdn_pkh[layer_i], 0, 0); m4Buf(m, CS->gdn_pdec[layer_i], 0, 1);
                    m4Buf(m, CS->gdn_pU[layer_i], 0, 2); m4Buf(m, CS->gdn_S[layer_i], 0, 3);
                    m4Bytes(m, &cm4->tp[cb], sizeof(TreeGDNPrm), 4);
                    [m->e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                uint32_t lm_cm = CS->Lmax, p0_cm = cm4->p0[cb];
                [m->e setComputePipelineState:P8->a_comp];
                m4Buf(m, CS->K8[layer_i], 0, 0); m4Buf(m, CS->KS[layer_i], 0, 1);
                m4Buf(m, CS->V8[layer_i], 0, 2); m4Buf(m, CS->VS[layer_i], 0, 3);
                m4Bytes(m, &cm4->tp[cb], sizeof(TreeGDNPrm), 4);
                m4Bytes(m, &p0_cm, 4, 5); m4Bytes(m, &lm_cm, 4, 6);
                m4Buf(m, CS->Vf[layer_i], 0, 7);
                [m->e dispatchThreadgroups:MTLSizeMake(256, 2, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
        }
    }
    m4Bar(m);

    if (!L->is_attn) {
        m4Dense1(m, P, 0, L->qkv.lrb, P->hrot, L->qkv.R_LR, TP2_HID, 8);
        m4Dense1(m, P, 1, L->z.lrb,   P->hrot, L->z.R_LR,   TP2_HID, 8);
        m4Dense1(m, P, 2, L->ab,      P->h16,  64,          TP2_HID, 8);
        m4Bar(m);
        m4Dense2(m, P, 0, P->tr32[0], P->tr16[0], L->qkv.R_LR, 8, 1);
        m4Dense2(m, P, 1, P->tr32[1], P->tr16[1], L->z.R_LR,   8, 1);
        if (g_r20 && P->g_gates_fr) {
            uint32_t sp8 = 8u;
            [m->e setComputePipelineState:P->g_gates_fr];
            m4Buf(m, P->part[2], 0, 0); m4Buf(m, L->dt, 0, 1); m4Buf(m, L->nega, 0, 2);
            m4Buf(m, P->beta, 0, 3); m4Buf(m, P->dec16, 0, 4); m4Bytes(m, &sp8, 4, 5);
            [m->e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(24, 16, 1)];
            m4Bar(m);
        } else {
            m4Dense2(m, P, 2, P->ab_out, P->dummy, 64, 8, 0);
            m4Bar(m);
            [m->e setComputePipelineState:P->g_gates];
            m4Buf(m, P->ab_out, 0, 0); m4Buf(m, L->dt, 0, 1); m4Buf(m, L->nega, 0, 2);
            m4Buf(m, P->beta, 0, 3); m4Buf(m, P->dec16, 0, 4);
            [m->e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(24, 16, 1)];
        }
        // Weight-bound QKV + Z projections ONCE at T=16 across both slots!
        m4VQ2x16(m, P, 0, &L->qkv, P->hrot, P->qkv_or_qg, P->dummy, 0);
        m4VQ2x16(m, P, 1, &L->z,   P->hrot, P->z_or_kp,   P->dummy, 0);
        m4Bar(m);

        // Parallel dual-slot GDN conv + direct recurrence into P->o_raw (zero g_split_gates_b2, zero g_pack_o_b2, -48 barriers!)
        {
            uint32_t t_offA = 0u, t_offB = 8u;
            [m->e setComputePipelineState:P->g_conv_qkv_b2];
            m4Buf(m, P->qkv_or_qg, 0, 0); m4Buf(m, SA->gdn_CS[layer_i], 0, 1); m4Buf(m, L->cw, 0, 2);
            m4Buf(m, P8->qh, 0, 3); m4Buf(m, (cm_idx[0] >= 0) ? SA->gdn_pkh_alt[layer_i] : SA->gdn_pkh[layer_i], 0, 4); m4Buf(m, P8->vh, 0, 5);
            m4Buf(m, P8->qkh, 0, 6); m4Buf(m, SA->gdn_pqkv[layer_i], 0, 7);
            m4Bytes(m, tpA, sizeof(*tpA), 8); m4Bytes(m, &t_offA, 4, 9);
            [m->e dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            m4Buf(m, P->qkv_or_qg, 0, 0); m4Buf(m, SB->gdn_CS[layer_i], 0, 1); m4Buf(m, L->cw, 0, 2);
            m4Buf(m, P->qh, 0, 3); m4Buf(m, (cm_idx[1] >= 0) ? SB->gdn_pkh_alt[layer_i] : SB->gdn_pkh[layer_i], 0, 4); m4Buf(m, P->vh, 0, 5);
            m4Buf(m, P->qkh, 0, 6); m4Buf(m, SB->gdn_pqkv[layer_i], 0, 7);
            m4Bytes(m, tpB, sizeof(*tpB), 8); m4Bytes(m, &t_offB, 4, 9);
            [m->e dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            m4Bar(m);

            uint32_t tiA[2] = {16u, 0u}, tiB[2] = {16u, 8u};
            if (cm_idx[0] >= 0) {
                [m->e setComputePipelineState:P8->g_rec_cm_qkh_b2];
                m4Buf(m, P8->qkh, 0, 0); m4Buf(m, P8->vh, 0, 1); m4Buf(m, P->dec16, 0, 2);
                m4Buf(m, P->beta, 0, 3); m4Buf(m, SA->gdn_S[layer_i], 0, 4);
                m4Buf(m, P->o_raw, 0, 5); m4Buf(m, SA->gdn_pU[layer_i], 0, 6);
                m4Bytes(m, tpA, sizeof(*tpA), 7);
                m4Buf(m, SA->gdn_pdec_alt[layer_i], 0, 8); m4Bytes(m, tiA, 8, 9);
                m4Buf(m, SA->gdn_pkh[layer_i], 0, 10); m4Buf(m, SA->gdn_pdec[layer_i], 0, 11);
                m4Bytes(m, &cm4->tp[cm_idx[0]], sizeof(TreeGDNPrm), 12);
                [m->e dispatchThreadgroups:MTLSizeMake(24, 2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [m->e setComputePipelineState:P8->g_rec_qkh_b2];
                m4Buf(m, P8->qkh, 0, 0); m4Buf(m, P8->vh, 0, 1); m4Buf(m, P->dec16, 0, 2);
                m4Buf(m, P->beta, 0, 3); m4Buf(m, SA->gdn_S[layer_i], 0, 4);
                m4Buf(m, P->o_raw, 0, 5); m4Buf(m, SA->gdn_pU[layer_i], 0, 6);
                m4Bytes(m, tpA, sizeof(*tpA), 7);
                m4Buf(m, SA->gdn_pdec[layer_i], 0, 8); m4Bytes(m, tiA, 8, 9);
                [m->e dispatchThreadgroups:MTLSizeMake(24, 2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            if (cm_idx[1] >= 0) {
                [m->e setComputePipelineState:P8->g_rec_cm_qkh_b2];
                m4Buf(m, P->qkh, 0, 0); m4Buf(m, P->vh, 0, 1); m4Buf(m, P->dec16, 0, 2);
                m4Buf(m, P->beta, 0, 3); m4Buf(m, SB->gdn_S[layer_i], 0, 4);
                m4Buf(m, P->o_raw, 0, 5); m4Buf(m, SB->gdn_pU[layer_i], 0, 6);
                m4Bytes(m, tpB, sizeof(*tpB), 7);
                m4Buf(m, SB->gdn_pdec_alt[layer_i], 0, 8); m4Bytes(m, tiB, 8, 9);
                m4Buf(m, SB->gdn_pkh[layer_i], 0, 10); m4Buf(m, SB->gdn_pdec[layer_i], 0, 11);
                m4Bytes(m, &cm4->tp[cm_idx[1]], sizeof(TreeGDNPrm), 12);
                [m->e dispatchThreadgroups:MTLSizeMake(24, 2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [m->e setComputePipelineState:P8->g_rec_qkh_b2];
                m4Buf(m, P->qkh, 0, 0); m4Buf(m, P->vh, 0, 1); m4Buf(m, P->dec16, 0, 2);
                m4Buf(m, P->beta, 0, 3); m4Buf(m, SB->gdn_S[layer_i], 0, 4);
                m4Buf(m, P->o_raw, 0, 5); m4Buf(m, SB->gdn_pU[layer_i], 0, 6);
                m4Bytes(m, tpB, sizeof(*tpB), 7);
                m4Buf(m, SB->gdn_pdec[layer_i], 0, 8); m4Bytes(m, tiB, 8, 9);
                [m->e dispatchThreadgroups:MTLSizeMake(24, 2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            m4Bar(m);
        }

        [m->e setComputePipelineState:P->dec_gnfw];
        m4Buf(m, P->o_raw, 0, 0); m4Buf(m, P->z_or_kp, 0, 1); m4Buf(m, L->nw, 0, 2);
        m4Buf(m, L->rot_out, 0, 3); m4Buf(m, P->orot, 0, 4); m4Bytes(m, &eps, 4, 5);
        [m->e dispatchThreadgroups:MTLSizeMake(3, 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);

        m4Dense1(m, P, 0, L->out.lrb, P->orot, L->out.R_LR, 3072, 6);
        m4Bar(m);
        m4Dense2(m, P, 0, P->tr32[0], P->tr16[0], L->out.R_LR, 6, 1);
        m4Bar(m);
        m4VQ2x16(m, P, 0, &L->out, P->orot, P->dummy, out_f16, 1);
    } else {
        m4Dense1(m, P, 0, L->q.lrb, P->hrot, L->q.R_LR, TP2_HID, 8);
        m4Dense1(m, P, 1, L->k.lrb, P->hrot, L->k.R_LR, TP2_HID, 8);
        m4Dense1(m, P, 2, L->v.lrb, P->hrot, L->v.R_LR, TP2_HID, 8);
        m4Bar(m);
        m4Dense2(m, P, 0, P->tr32[0], P->tr16[0], L->q.R_LR, 8, 1);
        m4Dense2(m, P, 1, P->tr32[1], P->tr16[1], L->k.R_LR, 8, 1);
        m4Dense2(m, P, 2, P->tr32[2], P->tr16[2], L->v.R_LR, 8, 1);
        m4Bar(m);
        m4VQ2x16(m, P, 0, &L->q, P->hrot, P->qkv_or_qg, P->dummy, 0);
        m4I8(m, P, 1, &L->k, P->hrot, P->z_or_kp);
        m4I8(m, P, 2, &L->v, P->hrot, P->vp);
        m4Bar(m);

        // Parallel dual-slot Attn prep + KV8 attention + combine (slotA uses P8 scratch, slotB uses disjoint P scratch!)
        {
            uint32_t t_offA = 0u, t_offB = 8u;
            AttnPrepB2Prm prmA = { p0A, SA->Lmax, 0u, eps };
            AttnPrepB2Prm prmB = { p0B, SB->Lmax, 8u, eps };

            [m->e setComputePipelineState:P->a_prep_b2];
            m4Buf(m, P->qkv_or_qg, 0, 0); m4Buf(m, P->z_or_kp, 0, 1); m4Buf(m, P->vp, 0, 2);
            m4Buf(m, L->qn, 0, 3); m4Buf(m, L->kn, 0, 4); m4Buf(m, P->cs, 0, 5);
            m4Buf(m, P8->Q8, 0, 6); m4Buf(m, P8->QS, 0, 7);
            m4Buf(m, SA->K8[layer_i], 0, 8); m4Buf(m, SA->KS[layer_i], 0, 9);
            m4Buf(m, SA->V8[layer_i], 0, 10); m4Buf(m, SA->VS[layer_i], 0, 11);
            m4Bytes(m, &prmA, sizeof(prmA), 12);
            m4Buf(m, SA->Vf[layer_i], 0, 13);
            [m->e dispatchThreadgroups:MTLSizeMake(16, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            m4Buf(m, P->qkv_or_qg, 0, 0); m4Buf(m, P->z_or_kp, 0, 1); m4Buf(m, P->vp, 0, 2);
            m4Buf(m, L->qn, 0, 3); m4Buf(m, L->kn, 0, 4); m4Buf(m, P->cs, 0, 5);
            m4Buf(m, P->Q8, 0, 6); m4Buf(m, P->QS, 0, 7);
            m4Buf(m, SB->K8[layer_i], 0, 8); m4Buf(m, SB->KS[layer_i], 0, 9);
            m4Buf(m, SB->V8[layer_i], 0, 10); m4Buf(m, SB->VS[layer_i], 0, 11);
            m4Bytes(m, &prmB, sizeof(prmB), 12);
            m4Buf(m, SB->Vf[layer_i], 0, 13);
            [m->e dispatchThreadgroups:MTLSizeMake(16, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            m4Bar(m);

            AttnPrm apA = *apA_in, apB = *apB_in;
            uint32_t nA = p0A + 8u, nB = p0B + 8u;
            uint32_t ckA = (nA <= 1024) ? 256 : ((nA <= 4096) ? 512 : ((nA <= 16384) ? 2048 : 4096));
            uint32_t ckB = (nB <= 1024) ? 256 : ((nB <= 4096) ? 512 : ((nB <= 16384) ? 2048 : 4096));
            uint32_t ncA = (nA + ckA - 1u) / ckA, ncB = (nB + ckB - 1u) / ckB;
            apA.n = nA; apA.p0 = p0A; apA.ck = ckA; apA.nc = ncA; apA.Lmax = SA->Lmax;
            apB.n = nB; apB.p0 = p0B; apB.ck = ckB; apB.nc = ncB; apB.Lmax = SB->Lmax;

            [m->e setComputePipelineState:P8->a_attn];
            m4Buf(m, P8->Q8, 0, 0); m4Buf(m, P8->QS, 0, 1);
            m4Buf(m, SA->K8[layer_i], 0, 2); m4Buf(m, SA->KS[layer_i], 0, 3);
            m4Buf(m, SA->V8[layer_i], 0, 4); m4Buf(m, SA->VS[layer_i], 0, 5);
            m4Buf(m, P8->OP, 0, 6); m4Buf(m, P8->MP, 0, 7); m4Buf(m, P8->LP, 0, 8);
            m4Bytes(m, &apA, sizeof(apA), 9);
            [m->e dispatchThreadgroups:MTLSizeMake(ncA, 3, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            m4Buf(m, P->Q8, 0, 0); m4Buf(m, P->QS, 0, 1);
            m4Buf(m, SB->K8[layer_i], 0, 2); m4Buf(m, SB->KS[layer_i], 0, 3);
            m4Buf(m, SB->V8[layer_i], 0, 4); m4Buf(m, SB->VS[layer_i], 0, 5);
            m4Buf(m, P->OP, 0, 6); m4Buf(m, P->MP, 0, 7); m4Buf(m, P->LP, 0, 8);
            m4Bytes(m, &apB, sizeof(apB), 9);
            [m->e dispatchThreadgroups:MTLSizeMake(ncB, 3, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            m4Bar(m);

            [m->e setComputePipelineState:P->a_comb_b2];
            m4Buf(m, P8->OP, 0, 0); m4Buf(m, P8->MP, 0, 1); m4Buf(m, P8->LP, 0, 2);
            m4Buf(m, P->qkv_or_qg, 0, 3); m4Buf(m, P->on, 0, 4);
            m4Bytes(m, &apA, sizeof(apA), 5); m4Bytes(m, &t_offA, 4, 6);
            [m->e dispatchThreadgroups:MTLSizeMake(16, 48, 2) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];

            m4Buf(m, P->OP, 0, 0); m4Buf(m, P->MP, 0, 1); m4Buf(m, P->LP, 0, 2);
            m4Buf(m, P->qkv_or_qg, 0, 3); m4Buf(m, P->on, 0, 4);
            m4Bytes(m, &apB, sizeof(apB), 5); m4Bytes(m, &t_offB, 4, 6);
            [m->e dispatchThreadgroups:MTLSizeMake(16, 48, 2) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
            m4Bar(m);
        }

        [m->e setComputePipelineState:P->dec_fwk];
        m4Buf(m, P->on, 0, 0); m4Buf(m, L->rot_out, 0, 1); m4Buf(m, P->orot, 0, 2);
        [m->e dispatchThreadgroups:MTLSizeMake(3, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);

        m4Dense1(m, P, 0, L->o.lrb, P->orot, L->o.R_LR, 3072, 6);
        m4Bar(m);
        m4Dense2(m, P, 0, P->tr32[0], P->tr16[0], L->o.R_LR, 6, 1);
        m4Bar(m);
        m4VQ2x16(m, P, 0, &L->o, P->orot, P->dummy, out_f16, 1);
    }
}

static API_AVAILABLE(macos(26.0)) void encodeHalfMixerBatch4M4(
    M4Enc *m, PipeT *P32, PipeT *P8, LayerGPU *L, int layer_i, int B,
    Tp2Slot *const S[4], id<MTLBuffer> xbuf, id<MTLBuffer> out_f16,
    const uint32_t p0[4], const TreeGDNPrm tp[4], const AttnPrm ap_in[4],
    const PendCommit4 *cm4)
{
    float eps = 1e-6f;
    uint32_t wh16 = L->is_attn ? 0u : 1u;
    [m->e setComputePipelineState:P32->dec_rfw];
    m4Buf(m, xbuf, 0, 0); m4Buf(m, L->ln1, 0, 1); m4Buf(m, L->rot_in, 0, 2);
    m4Buf(m, P32->dec_inv, 0, 3); m4Buf(m, P32->hrot, 0, 4); m4Buf(m, P32->h16, 0, 5);
    m4Bytes(m, &wh16, 4, 6);
    [m->e dispatchThreadgroups:MTLSizeMake(5, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    int cm_idx[4] = {-1, -1, -1, -1};
    int cm_used[4] = {0, 0, 0, 0};
    if (cm4 && cm4->valid && P8) {
        if (!L->is_attn && P8->g_rec_cm_qkh_b2) {
            for (int cb = 0; cb < cm4->B; cb++) {
                Tp2Slot *CS = &g_slots[cm4->sids[cb]];
                for (int b = 0; b < B; b++) {
                    if (CS == S[b] && cm_idx[b] < 0) { cm_idx[b] = cb; cm_used[cb] = 1; break; }
                }
            }
        }
        for (int cb = 0; cb < cm4->B; cb++) {
            Tp2Slot *CS = &g_slots[cm4->sids[cb]];
            if (!L->is_attn) {
                [m->e setComputePipelineState:P8->g_conv_c];
                m4Buf(m, CS->gdn_pqkv[layer_i], 0, 0); m4Buf(m, CS->gdn_CS[layer_i], 0, 1);
                m4Bytes(m, &cm4->tp[cb], sizeof(TreeGDNPrm), 2);
                [m->e dispatchThreadgroups:MTLSizeMake((5120u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (!cm_used[cb]) {
                    [m->e setComputePipelineState:P8->g_rec_c];
                    m4Buf(m, CS->gdn_pkh[layer_i], 0, 0); m4Buf(m, CS->gdn_pdec[layer_i], 0, 1);
                    m4Buf(m, CS->gdn_pU[layer_i], 0, 2); m4Buf(m, CS->gdn_S[layer_i], 0, 3);
                    m4Bytes(m, &cm4->tp[cb], sizeof(TreeGDNPrm), 4);
                    [m->e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                uint32_t lm_cm = CS->Lmax, p0_cm = cm4->p0[cb];
                [m->e setComputePipelineState:P8->a_comp];
                m4Buf(m, CS->K8[layer_i], 0, 0); m4Buf(m, CS->KS[layer_i], 0, 1);
                m4Buf(m, CS->V8[layer_i], 0, 2); m4Buf(m, CS->VS[layer_i], 0, 3);
                m4Bytes(m, &cm4->tp[cb], sizeof(TreeGDNPrm), 4);
                m4Bytes(m, &p0_cm, 4, 5); m4Bytes(m, &lm_cm, 4, 6);
                m4Buf(m, CS->Vf[layer_i], 0, 7);
                [m->e dispatchThreadgroups:MTLSizeMake(256, 2, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
        }
    }
    m4Bar(m);

    if (!L->is_attn) {
        m4Dense1(m, P32, 0, L->qkv.lrb, P32->hrot, L->qkv.R_LR, TP2_HID, 8);
        m4Dense1(m, P32, 1, L->z.lrb,   P32->hrot, L->z.R_LR,   TP2_HID, 8);
        m4Dense1(m, P32, 2, L->ab,      P32->h16,  64,          TP2_HID, 8);
        m4Bar(m);
        m4Dense2(m, P32, 0, P32->tr32[0], P32->tr16[0], L->qkv.R_LR, 8, 1);
        m4Dense2(m, P32, 1, P32->tr32[1], P32->tr16[1], L->z.R_LR,   8, 1);
        if (g_r20 && P32->g_gates_fr) {
            uint32_t sp8 = 8u;
            [m->e setComputePipelineState:P32->g_gates_fr];
            m4Buf(m, P32->part[2], 0, 0); m4Buf(m, L->dt, 0, 1); m4Buf(m, L->nega, 0, 2);
            m4Buf(m, P32->beta, 0, 3); m4Buf(m, P32->dec16, 0, 4); m4Bytes(m, &sp8, 4, 5);
            [m->e dispatchThreadgroups:MTLSizeMake(1, 2, 1) threadsPerThreadgroup:MTLSizeMake(24, 16, 1)];
            m4Bar(m);
        } else {
            m4Dense2(m, P32, 2, P32->ab_out, P32->dummy, 64, 8, 0);
            m4Bar(m);
            [m->e setComputePipelineState:P32->g_gates];
            m4Buf(m, P32->ab_out, 0, 0); m4Buf(m, L->dt, 0, 1); m4Buf(m, L->nega, 0, 2);
            m4Buf(m, P32->beta, 0, 3); m4Buf(m, P32->dec16, 0, 4);
            [m->e dispatchThreadgroups:MTLSizeMake(1, 2, 1) threadsPerThreadgroup:MTLSizeMake(24, 16, 1)];
        }
        // Weight-bound QKV + Z projections ONCE at T=32 across all B slots!
        m4VQ2x16(m, P32, 0, &L->qkv, P32->hrot, P32->qkv_or_qg, P32->dummy, 0);
        m4VQ2x16(m, P32, 1, &L->z,   P32->hrot, P32->z_or_kp,   P32->dummy, 0);
        m4Bar(m);

        // Parallel B-slot (up to 4) GDN conv + fused commit&recurrence directly into P32->o_raw!
        [m->e setComputePipelineState:P32->g_conv_qkv_b2];
        for (int b = 0; b < B; b++) {
            uint32_t t_off = (uint32_t)(b * 8);
            m4Buf(m, P32->qkv_or_qg, 0, 0); m4Buf(m, S[b]->gdn_CS[layer_i], 0, 1); m4Buf(m, L->cw, 0, 2);
            m4Buf(m, P32->qh,  (NSUInteger)b * 32768u, 3);
            m4Buf(m, (cm_idx[b] >= 0) ? S[b]->gdn_pkh_alt[layer_i] : S[b]->gdn_pkh[layer_i], 0, 4);
            m4Buf(m, P32->vh,  (NSUInteger)b * 98304u, 5); m4Buf(m, P32->qkh, (NSUInteger)b * 65536u, 6);
            m4Buf(m, S[b]->gdn_pqkv[layer_i], 0, 7);
            m4Bytes(m, &tp[b], sizeof(TreeGDNPrm), 8); m4Bytes(m, &t_off, 4, 9);
            [m->e dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        m4Bar(m);

        for (int b = 0; b < B; b++) {
            uint32_t ti[2] = {32u, (uint32_t)(b * 8)};
            if (cm_idx[b] >= 0) {
                [m->e setComputePipelineState:P8->g_rec_cm_qkh_b2];
                m4Buf(m, P32->qkh,  (NSUInteger)b * 65536u, 0); m4Buf(m, P32->vh, (NSUInteger)b * 98304u, 1);
                m4Buf(m, P32->dec16, 0, 2);                     m4Buf(m, P32->beta, 0, 3);
                m4Buf(m, S[b]->gdn_S[layer_i], 0, 4);           m4Buf(m, P32->o_raw, 0, 5);
                m4Buf(m, S[b]->gdn_pU[layer_i], 0, 6);          m4Bytes(m, &tp[b], sizeof(TreeGDNPrm), 7);
                m4Buf(m, S[b]->gdn_pdec_alt[layer_i], 0, 8);    m4Bytes(m, ti, 8, 9);
                m4Buf(m, S[b]->gdn_pkh[layer_i], 0, 10);        m4Buf(m, S[b]->gdn_pdec[layer_i], 0, 11);
                m4Bytes(m, &cm4->tp[cm_idx[b]], sizeof(TreeGDNPrm), 12);
                [m->e dispatchThreadgroups:MTLSizeMake(24, 2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [m->e setComputePipelineState:P8->g_rec_qkh_b2];
                m4Buf(m, P32->qkh,  (NSUInteger)b * 65536u, 0); m4Buf(m, P32->vh, (NSUInteger)b * 98304u, 1);
                m4Buf(m, P32->dec16, 0, 2);                     m4Buf(m, P32->beta, 0, 3);
                m4Buf(m, S[b]->gdn_S[layer_i], 0, 4);           m4Buf(m, P32->o_raw, 0, 5);
                m4Buf(m, S[b]->gdn_pU[layer_i], 0, 6);          m4Bytes(m, &tp[b], sizeof(TreeGDNPrm), 7);
                m4Buf(m, S[b]->gdn_pdec[layer_i], 0, 8);        m4Bytes(m, ti, 8, 9);
                [m->e dispatchThreadgroups:MTLSizeMake(24, 2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }
        m4Bar(m);

        [m->e setComputePipelineState:P32->dec_gnfw];
        m4Buf(m, P32->o_raw, 0, 0); m4Buf(m, P32->z_or_kp, 0, 1); m4Buf(m, L->nw, 0, 2);
        m4Buf(m, L->rot_out, 0, 3); m4Buf(m, P32->orot, 0, 4); m4Bytes(m, &eps, 4, 5);
        [m->e dispatchThreadgroups:MTLSizeMake(3, 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);

        m4Dense1(m, P32, 0, L->out.lrb, P32->orot, L->out.R_LR, 3072, 6);
        m4Bar(m);
        m4Dense2(m, P32, 0, P32->tr32[0], P32->tr16[0], L->out.R_LR, 6, 1);
        m4Bar(m);
        m4VQ2x16(m, P32, 0, &L->out, P32->orot, P32->dummy, out_f16, t32QWriteMode());
    } else {
        m4Dense1(m, P32, 0, L->q.lrb, P32->hrot, L->q.R_LR, TP2_HID, 8);
        m4Dense1(m, P32, 1, L->k.lrb, P32->hrot, L->k.R_LR, TP2_HID, 8);
        m4Dense1(m, P32, 2, L->v.lrb, P32->hrot, L->v.R_LR, TP2_HID, 8);
        m4Bar(m);
        m4Dense2(m, P32, 0, P32->tr32[0], P32->tr16[0], L->q.R_LR, 8, 1);
        m4Dense2(m, P32, 1, P32->tr32[1], P32->tr16[1], L->k.R_LR, 8, 1);
        m4Dense2(m, P32, 2, P32->tr32[2], P32->tr16[2], L->v.R_LR, 8, 1);
        m4Bar(m);
        m4VQ2x16(m, P32, 0, &L->q, P32->hrot, P32->qkv_or_qg, P32->dummy, 0);
        m4I8(m, P32, 1, &L->k, P32->hrot, P32->z_or_kp);
        m4I8(m, P32, 2, &L->v, P32->hrot, P32->vp);
        m4Bar(m);

        // Parallel B-slot Attn prep + KV8 attention + combine using 4 disjoint byte slices in P32 scratch!
        [m->e setComputePipelineState:P32->a_prep_b2];
        for (int b = 0; b < B; b++) {
            AttnPrepB2Prm prm = { p0[b], S[b]->Lmax, (uint32_t)(b * 8), eps };
            m4Buf(m, P32->qkv_or_qg, 0, 0); m4Buf(m, P32->z_or_kp, 0, 1); m4Buf(m, P32->vp, 0, 2);
            m4Buf(m, L->qn, 0, 3); m4Buf(m, L->kn, 0, 4); m4Buf(m, P32->cs, 0, 5);
            m4Buf(m, P32->Q8, (NSUInteger)b * 24576u, 6); m4Buf(m, P32->QS, (NSUInteger)b * 384u, 7);
            m4Buf(m, S[b]->K8[layer_i], 0, 8);  m4Buf(m, S[b]->KS[layer_i], 0, 9);
            m4Buf(m, S[b]->V8[layer_i], 0, 10); m4Buf(m, S[b]->VS[layer_i], 0, 11);
            m4Bytes(m, &prm, sizeof(prm), 12);
            m4Buf(m, S[b]->Vf[layer_i], 0, 13);
            [m->e dispatchThreadgroups:MTLSizeMake(16, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        m4Bar(m);

        AttnPrm apB[4];
        [m->e setComputePipelineState:P8->a_attn];
        for (int b = 0; b < B; b++) {
            apB[b] = ap_in[b];
            uint32_t n = p0[b] + 8u;
            uint32_t ck = (n <= 1024) ? 256 : ((n <= 4096) ? 512 : ((n <= 16384) ? 2048 : 4096));
            uint32_t nc = (n + ck - 1u) / ck;
            apB[b].n = n; apB[b].p0 = p0[b]; apB[b].ck = ck; apB[b].nc = nc; apB[b].Lmax = S[b]->Lmax;
            m4Buf(m, P32->Q8, (NSUInteger)b * 24576u, 0); m4Buf(m, P32->QS, (NSUInteger)b * 384u, 1);
            m4Buf(m, S[b]->K8[layer_i], 0, 2); m4Buf(m, S[b]->KS[layer_i], 0, 3);
            m4Buf(m, S[b]->V8[layer_i], 0, 4); m4Buf(m, S[b]->VS[layer_i], 0, 5);
            m4Buf(m, P32->OP, (NSUInteger)b * 9437184u, 6);
            m4Buf(m, P32->MP, (NSUInteger)b * 36864u,   7);
            m4Buf(m, P32->LP, (NSUInteger)b * 36864u,   8);
            m4Bytes(m, &apB[b], sizeof(AttnPrm), 9);
            [m->e dispatchThreadgroups:MTLSizeMake(nc, 3, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        m4Bar(m);

        [m->e setComputePipelineState:P32->a_comb_b2];
        for (int b = 0; b < B; b++) {
            uint32_t t_off = (uint32_t)(b * 8);
            m4Buf(m, P32->OP, (NSUInteger)b * 9437184u, 0);
            m4Buf(m, P32->MP, (NSUInteger)b * 36864u,   1);
            m4Buf(m, P32->LP, (NSUInteger)b * 36864u,   2);
            m4Buf(m, P32->qkv_or_qg, 0, 3); m4Buf(m, P32->on, 0, 4);
            m4Bytes(m, &apB[b], sizeof(AttnPrm), 5); m4Bytes(m, &t_off, 4, 6);
            [m->e dispatchThreadgroups:MTLSizeMake(16, 48, 2) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        }
        m4Bar(m);

        [m->e setComputePipelineState:P32->dec_fwk];
        m4Buf(m, P32->on, 0, 0); m4Buf(m, L->rot_out, 0, 1); m4Buf(m, P32->orot, 0, 2);
        [m->e dispatchThreadgroups:MTLSizeMake(3, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);

        m4Dense1(m, P32, 0, L->o.lrb, P32->orot, L->o.R_LR, 3072, 6);
        m4Bar(m);
        m4Dense2(m, P32, 0, P32->tr32[0], P32->tr16[0], L->o.R_LR, 6, 1);
        m4Bar(m);
        m4VQ2x16(m, P32, 0, &L->o, P32->orot, P32->dummy, out_f16, t32QWriteMode());
    }
}

static API_AVAILABLE(macos(26.0)) void encodeGpuFFNSliceM4(M4Enc *m, PipeT *P, LayerGPU *L,
                                                           id<MTLBuffer> xbuf, id<MTLBuffer> y_out_f16) {
    int T = P->T;
    int use_1p = (g_dense_1p && P->dense_lr && T == 8);
    int use_r20 = 0; // m4VQ2x64 directly uses R20 _c kernels with tr16!
    uint32_t wh0 = 0u;
    [m->e setComputePipelineState:P->dec_rfw];
    m4Buf(m, xbuf, 0, 0); m4Buf(m, L->ln2, 0, 1); m4Buf(m, L->rot_mlp_in, 0, 2);
    m4Buf(m, P->dec_inv, 0, 3); m4Buf(m, P->hrot, 0, 4); m4Buf(m, P->h16, 0, 5);
    m4Bytes(m, &wh0, 4, 6);
    [m->e dispatchThreadgroups:MTLSizeMake(5, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);

    if (use_r20) {
        uint32_t gu_sp = (P->dsk_sg1 && L->ffn_g.R_LR <= 32) ? 16u : 8u;
        if (L->ffn_g.R_LR > 0) {
            m4Dense1(m, P, 0, L->ffn_g.lrb, P->hrot, L->ffn_g.R_LR, TP2_HID, gu_sp);
            m4Dense1(m, P, 1, L->ffn_u.lrb, P->hrot, L->ffn_u.R_LR, TP2_HID, gu_sp);
            m4Bar(m);
        }
        m4VQ2x64FR(m, P, 0, &L->ffn_g, P->hrot, P->dummy, P->ffn_g32, 1, L->ffn_g.R_LR > 0 ? gu_sp : 0u);
        m4VQ2x64FR(m, P, 1, &L->ffn_u, P->hrot, P->dummy, P->ffn_u32, 1, L->ffn_u.R_LR > 0 ? gu_sp : 0u);
        m4Bar(m);

        [m->e setComputePipelineState:P->dec_swfw_h16];
        m4Buf(m, P->ffn_g32, 0, 0); m4Buf(m, P->ffn_u32, 0, 1);
        m4Buf(m, L->rot_mlp_mid_gpu, 0, 2); m4Buf(m, P->ffn_arot, 0, 3);
        [m->e dispatchThreadgroups:MTLSizeMake(L->F_gpu / 1024u, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);

        uint32_t d_splits = (P->dsk_sg1 && L->ffn_d.R_LR <= 32 && (L->F_gpu % 512u) == 0u) ? 16u : ((L->F_gpu % 8u == 0u) ? 8u : 4u);
        if (L->ffn_d.R_LR > 0) {
            m4Dense1(m, P, 0, L->ffn_d.lrb, P->ffn_arot, L->ffn_d.R_LR, L->F_gpu, d_splits);
            m4Bar(m);
        }
        m4VQ2x64FR(m, P, 0, &L->ffn_d, P->ffn_arot, P->dummy, y_out_f16, 1, L->ffn_d.R_LR > 0 ? d_splits : 0u);
        return;
    }

    if (L->ffn_g.R_LR > 0) {
        if (use_1p) {
            m4Dense1Pass(m, P, L->ffn_g.lrb, P->hrot, P->tr32[0], P->tr16[0], L->ffn_g.R_LR, TP2_HID, 1);
            m4Dense1Pass(m, P, L->ffn_u.lrb, P->hrot, P->tr32[1], P->tr16[1], L->ffn_u.R_LR, TP2_HID, 1);
            m4Bar(m);
        } else {
            uint32_t gu_sp = (T == 32) ? g_t32_sp : ((P->dsk_sg1 && L->ffn_g.R_LR <= 32) ? 16u : 8u);
            m4Dense1(m, P, 0, L->ffn_g.lrb, P->hrot, L->ffn_g.R_LR, TP2_HID, gu_sp);
            m4Dense1(m, P, 1, L->ffn_u.lrb, P->hrot, L->ffn_u.R_LR, TP2_HID, gu_sp);
            m4Bar(m);
            m4Dense2(m, P, 0, P->tr32[0], P->tr16[0], L->ffn_g.R_LR, gu_sp, 1);
            m4Dense2(m, P, 1, P->tr32[1], P->tr16[1], L->ffn_u.R_LR, gu_sp, 1);
            m4Bar(m);
        }
    }
    m4VQ2x64(m, P, 0, &L->ffn_g, P->hrot, P->dummy, P->ffn_g32, 1);
    m4VQ2x64(m, P, 1, &L->ffn_u, P->hrot, P->dummy, P->ffn_u32, 1);
    m4Bar(m);

    [m->e setComputePipelineState:P->dec_swfw_h16];
    m4Buf(m, P->ffn_g32, 0, 0); m4Buf(m, P->ffn_u32, 0, 1);
    m4Buf(m, L->rot_mlp_mid_gpu, 0, 2); m4Buf(m, P->ffn_arot, 0, 3);
    [m->e dispatchThreadgroups:MTLSizeMake(L->F_gpu / 1024u, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);

    uint32_t d_splits = (T == 32 && (L->F_gpu % (g_t32_sp * 32u)) == 0u) ? g_t32_sp
        : ((P->dsk_sg1 && L->ffn_d.R_LR <= 32 && (L->F_gpu % 512u) == 0u) ? 16u : ((L->F_gpu % 8u == 0u) ? 8u : 4u));
    if (L->ffn_d.R_LR > 0) {
        if (use_1p) {
            m4Dense1Pass(m, P, L->ffn_d.lrb, P->ffn_arot, P->tr32[0], P->tr16[0], L->ffn_d.R_LR, L->F_gpu, 1);
            m4Bar(m);
        } else {
            m4Dense1(m, P, 0, L->ffn_d.lrb, P->ffn_arot, L->ffn_d.R_LR, L->F_gpu, d_splits);
            m4Bar(m);
            m4Dense2(m, P, 0, P->tr32[0], P->tr16[0], L->ffn_d.R_LR, d_splits, 1);
            m4Bar(m);
        }
    }
    m4VQ2x64(m, P, 0, &L->ffn_d, P->ffn_arot, P->dummy, y_out_f16, (T == 32) ? t32QWriteMode() : 1u);
}

// ---- Option B: T=64 / T=128 Prefill Half-Mixer + GPU FFN Encoders (in-place CS/S and K8/KS/V8/VS) ------------------
static void encodeHalfMixerPF64(id<MTLComputeCommandEncoder> e, PipeT *P, LayerGPU *L, uint32_t Lmax,
                                id<MTLBuffer> xbuf, id<MTLBuffer> out_f16, id<MTLBuffer> csBuf,
                                uint32_t p0, uint32_t nv) {
    uint32_t Tp = (uint32_t)P->T;
    float eps = 1e-6f;
    uint32_t add0 = 0;
    [e setComputePipelineState:P->pf_rp3];
    [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:P->dummy offset:0 atIndex:1]; [e setBuffer:P->dummy offset:0 atIndex:2];
    [e setBuffer:P->pf_rms_p offset:0 atIndex:3]; [e setBytes:&add0 length:4 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(16, (Tp >= 128u) ? (Tp / 128u) : (Tp / 32u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    uint32_t wh16 = L->is_attn ? 0u : 1u;
    if (P->pf_rfw8 && Tp >= 128u) {
        [e setComputePipelineState:P->pf_rfw8];
        [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:L->ln1 offset:0 atIndex:1]; [e setBuffer:L->rot_in offset:0 atIndex:2];
        [e setBuffer:P->hrot offset:0 atIndex:3]; [e setBuffer:P->h16 offset:0 atIndex:4]; [e setBuffer:P->pf_rms_p offset:0 atIndex:5];
        [e setBytes:&eps length:4 atIndex:6]; [e setBytes:&wh16 length:4 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(5, Tp / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [e setComputePipelineState:P->pf_rfw4];
        [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:L->ln1 offset:0 atIndex:1]; [e setBuffer:L->rot_in offset:0 atIndex:2];
        [e setBuffer:P->hrot offset:0 atIndex:3]; [e setBuffer:P->h16 offset:0 atIndex:4]; [e setBuffer:P->pf_rms_p offset:0 atIndex:5];
        [e setBytes:&eps length:4 atIndex:6]; [e setBytes:&wh16 length:4 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(5, Tp / 4u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    uint32_t sp5 = (Tp >= 256u) ? 2u : 8u;
    uint32_t sp3 = (Tp >= 256u) ? 2u : 6u;
    if (!L->is_attn) {
        encDense1(e, P, 0, L->qkv.lrb, P->hrot, L->qkv.R_LR, TP2_HID, sp5);
        encDense1(e, P, 1, L->z.lrb,   P->hrot, L->z.R_LR,   TP2_HID, sp5);
        encDense1(e, P, 2, L->ab,      P->h16,  64,          TP2_HID, sp5);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->qkv.R_LR, sp5, 1);
        encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->z.R_LR,   sp5, 1);
        encDense2(e, P, 2, P->ab_out,  P->dummy,   64,          sp5, 0);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->pf_gg];
        [e setBuffer:P->ab_out offset:0 atIndex:0]; [e setBuffer:L->dt offset:0 atIndex:1]; [e setBuffer:L->nega offset:0 atIndex:2];
        [e setBuffer:P->beta offset:0 atIndex:3]; [e setBuffer:P->pf_dec offset:0 atIndex:4]; [e setBytes:&nv length:4 atIndex:5];
        [e dispatchThreads:MTLSizeMake(24, Tp, 1) threadsPerThreadgroup:MTLSizeMake(24, 8, 1)];

        encVQ2x16Body(e, P, 0, &L->qkv, P->hrot, P->qkv_or_qg, P->dummy, 0);
        encVQ2x16Body(e, P, 1, &L->z,   P->hrot, P->z_or_kp,   P->dummy, 0);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->pf_gc];
        [e setBuffer:P->qkv_or_qg offset:0 atIndex:0]; [e setBuffer:L->CS offset:0 atIndex:1]; [e setBuffer:L->cw offset:0 atIndex:2];
        [e setBuffer:P->qh offset:0 atIndex:3]; [e setBuffer:P->pf_kh offset:0 atIndex:4]; [e setBuffer:P->vh offset:0 atIndex:5];
        [e setBytes:&nv length:4 atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(40, Tp / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->pf_gr];
        [e setBuffer:P->qh offset:0 atIndex:0]; [e setBuffer:P->pf_kh offset:0 atIndex:1]; [e setBuffer:P->vh offset:0 atIndex:2];
        [e setBuffer:P->pf_dec offset:0 atIndex:3]; [e setBuffer:P->beta offset:0 atIndex:4];
        [e setBuffer:L->S offset:0 atIndex:5]; [e setBuffer:P->o_raw offset:0 atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->pf_gnf4];
        [e setBuffer:P->o_raw offset:0 atIndex:0]; [e setBuffer:P->z_or_kp offset:0 atIndex:1]; [e setBuffer:L->nw offset:0 atIndex:2];
        [e setBuffer:L->rot_out offset:0 atIndex:3]; [e setBuffer:P->orot offset:0 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(3, Tp / 4u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense1(e, P, 0, L->out.lrb, P->orot, L->out.R_LR, 3072, sp3);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->out.R_LR, sp3, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encVQ2x16Body(e, P, 0, &L->out, P->orot, P->pf_out32, out_f16, 1);
    } else {
        encDense1(e, P, 0, L->q.lrb, P->hrot, L->q.R_LR, TP2_HID, sp5);
        encDense1(e, P, 1, L->k.lrb, P->hrot, L->k.R_LR, TP2_HID, sp5);
        encDense1(e, P, 2, L->v.lrb, P->hrot, L->v.R_LR, TP2_HID, sp5);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->q.R_LR, sp5, 1);
        encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->k.R_LR, sp5, 1);
        encDense2(e, P, 2, P->tr32[2], P->tr16[2], L->v.R_LR, sp5, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encVQ2x16Body(e, P, 0, &L->q, P->hrot, P->qkv_or_qg, P->dummy, 0);
        encI8Body(e, P, 1, &L->k, P->hrot, P->z_or_kp);
        encI8Body(e, P, 2, &L->v, P->hrot, P->vp);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t lm = Lmax;
        [e setComputePipelineState:P->a_prep];
        [e setBuffer:P->qkv_or_qg offset:0 atIndex:0]; [e setBuffer:P->z_or_kp offset:0 atIndex:1]; [e setBuffer:P->vp offset:0 atIndex:2];
        [e setBuffer:L->qn offset:0 atIndex:3]; [e setBuffer:L->kn offset:0 atIndex:4]; [e setBuffer:csBuf offset:0 atIndex:5];
        [e setBuffer:P->Q8 offset:0 atIndex:6]; [e setBuffer:P->QS offset:0 atIndex:7];
        [e setBuffer:L->K8 offset:0 atIndex:8]; [e setBuffer:L->KS offset:0 atIndex:9];
        [e setBuffer:L->V8 offset:0 atIndex:10]; [e setBuffer:L->VS offset:0 atIndex:11];
        [e setBytes:&p0 length:4 atIndex:12]; [e setBytes:&lm length:4 atIndex:13]; [e setBytes:&eps length:4 atIndex:14];
        [e setBuffer:L->Vf offset:0 atIndex:15];
        [e dispatchThreadgroups:MTLSizeMake(16, Tp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t tk_sel = (g_attn_tk > 0u && g_attn_tk <= 2048u) ? g_attn_tk : 2048u;
        uint32_t TK = g_fp8_attn ? tk_sel : 2048u;
        uint32_t n_halves = (Tp >= 256u) ? (Tp / 128u) : 1u;
        uint32_t T_sub = (Tp >= 256u) ? 128u : Tp;
        uint32_t rt_cnt = 6u * (T_sub / 64u), row_cnt = 12u * T_sub;
        uint32_t rt_pv_f8 = (T_sub >= 128u) ? 6u : rt_cnt;
        for (uint32_t hf = 0; hf < n_halves; hf++) {
            uint32_t p0_h = p0 + hf * 128u;
            uint32_t nv_h = (Tp >= 256u) ? ((nv > hf * 128u) ? ((nv - hf * 128u > 128u) ? 128u : (nv - hf * 128u)) : 0u) : nv;
            if (nv_h == 0u) continue;
            uint32_t ntot = p0_h + nv_h, ntiles = (ntot + TK - 1) / TK;
            NSUInteger q8_off = (NSUInteger)hf * 12u * 128u * 256u;
            NSUInteger qs_off = (NSUInteger)hf * 12u * 128u * 4u;
            for (uint32_t ti = 0; ti < ntiles; ti++) {
                uint32_t a = ti * TK;
                uint32_t n = (ntot - a < TK) ? (ntot - a) : TK;
                uint32_t isf = (ti == 0), isl = (ti == ntiles - 1) ? (hf + 1u) : 0u;
                [e setComputePipelineState:P->pf_aqk];
                [e setBuffer:P->Q8 offset:q8_off atIndex:0]; [e setBuffer:L->K8 offset:0 atIndex:1]; [e setBuffer:P->pf_Sc offset:0 atIndex:2];
                [e setBuffer:P->QS offset:qs_off atIndex:3]; [e setBuffer:L->KS offset:0 atIndex:4];
                [e setBytes:&lm length:4 atIndex:5]; [e setBytes:&a length:4 atIndex:6]; [e setBytes:&TK length:4 atIndex:7];
                [e dispatchThreadgroups:(Tp >= 256u ? MTLSizeMake(rt_cnt, (n + 127u) / 128u, 2) : MTLSizeMake((n + 127u) / 128u, rt_cnt, 2))
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (g_fp8_attn) {
                    if (P->pf_asm_f8_512 && n <= 512u && (n & 3u) == 0u) {
                        [e setComputePipelineState:P->pf_asm_f8_512];
                        [e setBuffer:P->pf_Sc offset:0 atIndex:0]; [e setBuffer:P->pf_P8 offset:0 atIndex:1]; [e setBuffer:P->pf_stt offset:0 atIndex:2];
                        [e setBytes:&a length:4 atIndex:3]; [e setBytes:&n length:4 atIndex:4];
                        [e setBytes:&p0_h length:4 atIndex:5]; [e setBytes:&TK length:4 atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(row_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [e setComputePipelineState:P->pf_asm_f8];
                        [e setBuffer:P->pf_Sc offset:0 atIndex:0]; [e setBuffer:P->pf_P8 offset:0 atIndex:1]; [e setBuffer:P->pf_stt offset:0 atIndex:2];
                        [e setBytes:&a length:4 atIndex:3]; [e setBytes:&n length:4 atIndex:4];
                        [e setBytes:&p0_h length:4 atIndex:5]; [e setBytes:&TK length:4 atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(row_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (P->pf_apv_f8_m && T_sub >= 128u) {
                        id<MTLBuffer> st_in  = (ti & 1u) ? P->pf_sta : P->pf_stb;
                        id<MTLBuffer> st_out = (ti & 1u) ? P->pf_stb : P->pf_sta;
                        [e setComputePipelineState:P->pf_apv_f8_m];
                        [e setBuffer:P->pf_P8 offset:0 atIndex:0]; [e setBuffer:L->Vf offset:0 atIndex:1]; [e setBuffer:P->pf_Oa offset:0 atIndex:2];
                        [e setBuffer:P->pf_stt offset:0 atIndex:3]; [e setBuffer:st_in offset:0 atIndex:4]; [e setBuffer:st_out offset:0 atIndex:5];
                        [e setBuffer:P->qkv_or_qg offset:0 atIndex:6]; [e setBuffer:P->on offset:0 atIndex:7];
                        [e setBytes:&lm length:4 atIndex:8]; [e setBytes:&a length:4 atIndex:9]; [e setBytes:&n length:4 atIndex:10];
                        [e setBytes:&isf length:4 atIndex:11]; [e setBytes:&isl length:4 atIndex:12];
                        [e dispatchThreadgroups:MTLSizeMake(4, rt_pv_f8, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else {
                        [e setComputePipelineState:P->pf_apv_f8];
                        [e setBuffer:P->pf_P8 offset:0 atIndex:0]; [e setBuffer:L->Vf offset:0 atIndex:1]; [e setBuffer:P->pf_Ot offset:0 atIndex:2];
                        [e setBytes:&lm length:4 atIndex:3]; [e setBytes:&a length:4 atIndex:4]; [e setBytes:&n length:4 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(4, rt_pv_f8, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        [e setComputePipelineState:P->pf_amg];
                        [e setBuffer:P->pf_Ot offset:0 atIndex:0]; [e setBuffer:P->pf_stt offset:0 atIndex:1]; [e setBuffer:P->pf_Oa offset:0 atIndex:2];
                        [e setBuffer:P->pf_sta offset:0 atIndex:3]; [e setBuffer:P->qkv_or_qg offset:0 atIndex:4]; [e setBuffer:P->on offset:0 atIndex:5];
                        [e setBytes:&isf length:4 atIndex:6]; [e setBytes:&isl length:4 atIndex:7];
                        [e dispatchThreadgroups:MTLSizeMake(row_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                } else {
                    [e setComputePipelineState:P->pf_asm];
                    [e setBuffer:P->pf_Sc offset:0 atIndex:0]; [e setBuffer:P->pf_stt offset:0 atIndex:1];
                    [e setBuffer:L->VS offset:0 atIndex:2]; [e setBytes:&lm length:4 atIndex:3];
                    [e setBytes:&a length:4 atIndex:4]; [e setBytes:&n length:4 atIndex:5];
                    [e setBytes:&p0_h length:4 atIndex:6]; [e setBytes:&TK length:4 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(row_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [e setComputePipelineState:P->pf_apv];
                    [e setBuffer:P->pf_Sc offset:0 atIndex:0]; [e setBuffer:L->V8 offset:0 atIndex:1]; [e setBuffer:P->pf_Ot offset:0 atIndex:2];
                    [e setBytes:&lm length:4 atIndex:3]; [e setBytes:&a length:4 atIndex:4];
                    [e setBytes:&n length:4 atIndex:5]; [e setBytes:&TK length:4 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(4, rt_cnt, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [e setComputePipelineState:P->pf_amg];
                    [e setBuffer:P->pf_Ot offset:0 atIndex:0]; [e setBuffer:P->pf_stt offset:0 atIndex:1]; [e setBuffer:P->pf_Oa offset:0 atIndex:2];
                    [e setBuffer:P->pf_sta offset:0 atIndex:3]; [e setBuffer:P->qkv_or_qg offset:0 atIndex:4]; [e setBuffer:P->on offset:0 atIndex:5];
                    [e setBytes:&isf length:4 atIndex:6]; [e setBytes:&isl length:4 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(row_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
        }

        [e setComputePipelineState:P->pf_fw4];
        [e setBuffer:P->on offset:0 atIndex:0]; [e setBuffer:L->rot_out offset:0 atIndex:1]; [e setBuffer:P->orot offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(3, Tp / 4u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense1(e, P, 0, L->o.lrb, P->orot, L->o.R_LR, 3072, sp3);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->o.R_LR, sp3, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encVQ2x16Body(e, P, 0, &L->o, P->orot, P->pf_out32, out_f16, 1);
    }
}

static void encodeGpuFFNSlicePF64(id<MTLComputeCommandEncoder> e, PipeT *P, LayerGPU *L, uint32_t F_sub,
                                  id<MTLBuffer> xbuf, id<MTLBuffer> y_out_f16) {
    if (F_sub == 0) return;
    uint32_t Tp = (uint32_t)P->T;
    uint32_t r_off = L->F_gpu - F_sub;
    float eps = 1e-6f;
    uint32_t add0 = 0;
    [e setComputePipelineState:P->pf_rp3];
    [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:P->dummy offset:0 atIndex:1]; [e setBuffer:P->dummy offset:0 atIndex:2];
    [e setBuffer:P->pf_rms_p offset:0 atIndex:3]; [e setBytes:&add0 length:4 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(16, (Tp >= 128u) ? (Tp / 128u) : (Tp / 32u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    uint32_t wh16 = 0u;
    if (P->pf_rfw8 && Tp >= 128u) {
        [e setComputePipelineState:P->pf_rfw8];
        [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:L->ln2 offset:0 atIndex:1]; [e setBuffer:L->rot_mlp_in offset:0 atIndex:2];
        [e setBuffer:P->hrot offset:0 atIndex:3]; [e setBuffer:P->h16 offset:0 atIndex:4]; [e setBuffer:P->pf_rms_p offset:0 atIndex:5];
        [e setBytes:&eps length:4 atIndex:6]; [e setBytes:&wh16 length:4 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(5, Tp / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [e setComputePipelineState:P->pf_rfw4];
        [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:L->ln2 offset:0 atIndex:1]; [e setBuffer:L->rot_mlp_in offset:0 atIndex:2];
        [e setBuffer:P->hrot offset:0 atIndex:3]; [e setBuffer:P->h16 offset:0 atIndex:4]; [e setBuffer:P->pf_rms_p offset:0 atIndex:5];
        [e setBytes:&eps length:4 atIndex:6]; [e setBytes:&wh16 length:4 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(5, Tp / 4u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (L->ffn_g.R_LR > 0) {
        encDense1(e, P, 0, L->ffn_g.lrb, P->hrot, L->ffn_g.R_LR, TP2_HID, 8);
        encDense1(e, P, 1, L->ffn_u.lrb, P->hrot, L->ffn_u.R_LR, TP2_HID, 8);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->ffn_g.R_LR, 8, 1);
        encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->ffn_u.R_LR, 8, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    encVQ2x64BodySub(e, P, 0, &L->ffn_g, r_off, F_sub, TP2_HID, 0, P->hrot, P->ffn_g32, P->dummy, 0);
    encVQ2x64BodySub(e, P, 1, &L->ffn_u, r_off, F_sub, TP2_HID, 0, P->hrot, P->ffn_u32, P->dummy, 0);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:P->pf_swf4];
    [e setBuffer:P->ffn_g32 offset:0 atIndex:0]; [e setBuffer:P->ffn_u32 offset:0 atIndex:1];
    [e setBuffer:L->rot_mlp_mid_gpu offset:(NSUInteger)r_off * 4u atIndex:2]; [e setBuffer:P->ffn_arot offset:0 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(F_sub / 1024, Tp / 4u, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    uint32_t d_splits = (F_sub >= 2048u) ? 8u : 4u;
    if (L->ffn_d.R_LR > 0) {
        encDense1Sub(e, P, 0, L->ffn_d.lrb, P->ffn_arot, L->ffn_d.R_LR, F_sub, L->F_gpu, r_off, d_splits);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->ffn_d.R_LR, d_splits, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    encVQ2x64BodySub(e, P, 0, &L->ffn_d, 0, TP2_HID, F_sub, r_off, P->ffn_arot, P->pf_out32, y_out_f16, 1);
}

static id<MTLCommandBuffer> commitRank64Async(id<MTLCommandQueue> q, PipeT *P, Rank64 *R, uint32_t p0, const TreeGDNPrm *tp) {
    id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    uint32_t lm = R->Lmax;
    for (int i = 0; i < R->n_layers; i++) {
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
            [e setBuffer:L->Vf offset:0 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(256, 2, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }
    [e endEncoding];
    [cb commit];
    return cb;
}

static void commitRank64(id<MTLCommandQueue> q, PipeT *P, Rank64 *R, uint32_t p0, const TreeGDNPrm *tp) {
    id<MTLCommandBuffer> cb = commitRank64Async(q, P, R, p0, tp);
    [cb waitUntilCompleted];
}

static void flushPendingCommit4(PipeT *P8, Rank64 *R) {
    if (!g_pend_cm4.valid) return;
    if (@available(macOS 26.0, *)) {
        if (g_m4.ready && P8) {
            waitM4PendingCommitCPU();
            [g_m4.alloc[2] reset];
            [g_m4.cb[2] beginCommandBufferWithAllocator:g_m4.alloc[2]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[2] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[2]];
                M4Enc m = {e, g_m4.at[2], (uint8_t *)g_m4.cbuf[2].contents, g_m4.cbuf[2].gpuAddress, 0u};
                for (int b = 0; b < g_pend_cm4.B; b++) {
                    Tp2Slot *CS = &g_slots[g_pend_cm4.sids[b]];
                    uint32_t p0_cm = g_pend_cm4.p0[b], lm_cm = CS->Lmax;
                    uint32_t o_tp = (m.coff + 15u) & ~15u; memcpy(m.cp + o_tp, &g_pend_cm4.tp[b], sizeof(TreeGDNPrm)); m.coff = o_tp + (uint32_t)sizeof(TreeGDNPrm);
                    uint32_t o_p0 = (m.coff + 15u) & ~15u; memcpy(m.cp + o_p0, &p0_cm, 4); m.coff = o_p0 + 4u;
                    uint32_t o_lm = (m.coff + 15u) & ~15u; memcpy(m.cp + o_lm, &lm_cm, 4); m.coff = o_lm + 4u;
                    uint64_t gpu_tp = m.cgpu + (uint64_t)o_tp, gpu_p0 = m.cgpu + (uint64_t)o_p0, gpu_lm = m.cgpu + (uint64_t)o_lm;
                    for (int i = 0; i < R->n_layers; i++) {
                        if (!R->L[i].is_attn) {
                            [m.e setComputePipelineState:P8->g_conv_c];
                            m4Buf(&m, CS->gdn_pqkv[i], 0, 0); m4Buf(&m, CS->gdn_CS[i], 0, 1);
                            [m.at setAddress:gpu_tp atIndex:2];
                            [m.e dispatchThreadgroups:MTLSizeMake((5120u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [m.e setComputePipelineState:P8->g_rec_c];
                            m4Buf(&m, CS->gdn_pkh[i], 0, 0); m4Buf(&m, CS->gdn_pdec[i], 0, 1);
                            m4Buf(&m, CS->gdn_pU[i], 0, 2); m4Buf(&m, CS->gdn_S[i], 0, 3);
                            [m.at setAddress:gpu_tp atIndex:4];
                            [m.e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [m.e setComputePipelineState:P8->a_comp];
                            m4Buf(&m, CS->K8[i], 0, 0); m4Buf(&m, CS->KS[i], 0, 1);
                            m4Buf(&m, CS->V8[i], 0, 2); m4Buf(&m, CS->VS[i], 0, 3);
                            [m.at setAddress:gpu_tp atIndex:4];
                            [m.at setAddress:gpu_p0 atIndex:5];
                            [m.at setAddress:gpu_lm atIndex:6];
                            m4Buf(&m, CS->Vf[i], 0, 7);
                            [m.e dispatchThreadgroups:MTLSizeMake(256, 2, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        }
                    }
                }
                [e endEncoding];
            }
            [g_m4.cb[2] endCommandBuffer];
            uint64_t ev_cm = ++P8->spin_val;
            id<MTL4CommandBuffer> cbcm = g_m4.cb[2];
            [g_m4.q4 commit:&cbcm count:1];
            [g_m4.q4 signalEvent:P8->spin_ev value:ev_cm];
            while (P8->spin_ev.signaledValue < ev_cm) {}
        }
    }
    g_pend_cm4.valid = 0;
}

static void flushPendingCommit(id<MTLCommandQueue> q, PipeT *P, PipeT *P8, Rank64 *R) {
    waitM4PendingCommitCPU();
    if (g_pend_cm4.valid) flushPendingCommit4(P8, R);
    if (!g_pend_cm.valid) return;
    PipeT *P_cm = (g_pend_cm.T_cm == 8 && P8) ? P8 : P;
    @autoreleasepool { commitRank64(q, P_cm, R, g_pend_cm.p0, &g_pend_cm.tp); }
    g_pend_cm.valid = 0;
}

static uint32_t chooseSlotLmax(uint32_t need) {
    static const uint32_t ladder[] = { 8192u, 16384u, 24576u, 32768u, 49152u, 65536u, 81920u, 98304u, 131072u, 196608u };
    if (need == 0u) need = 8192u;
    for (size_t k = 0; k < sizeof(ladder) / sizeof(ladder[0]); k++) {
        if (ladder[k] >= need) {
            uint32_t pick = ladder[k];
            if (pick > g_max_slot_lmax) pick = g_max_slot_lmax;
            return pick;
        }
    }
    return g_max_slot_lmax;
}

static void copyKvRangeLayer(id<MTLBuffer> sK8, id<MTLBuffer> sKS, id<MTLBuffer> sV8, id<MTLBuffer> sVS, id<MTLBuffer> sVf, uint32_t sL,
                             id<MTLBuffer> dK8, id<MTLBuffer> dKS, id<MTLBuffer> dV8, id<MTLBuffer> dVS, id<MTLBuffer> dVf, uint32_t dL,
                             uint32_t nrows) {
    if (nrows == 0u) return;
    const uint8_t *sk8 = (const uint8_t *)sK8.contents; uint8_t *dk8 = (uint8_t *)dK8.contents;
    for (uint32_t r = 0u; r < 512u; r++) {
        memcpy(dk8 + (size_t)r * dL, sk8 + (size_t)r * sL, nrows);
    }
    const uint16_t *sks = (const uint16_t *)sKS.contents; uint16_t *dks = (uint16_t *)dKS.contents;
    const uint16_t *svs = (const uint16_t *)sVS.contents; uint16_t *dvs = (uint16_t *)dVS.contents;
    const uint8_t  *sv8 = (const uint8_t *)sV8.contents;  uint8_t  *dv8 = (uint8_t *)dV8.contents;
    for (uint32_t h = 0u; h < 2u; h++) {
        memcpy(dks + (size_t)h * dL, sks + (size_t)h * sL, (size_t)nrows * 2u);
        memcpy(dvs + (size_t)h * dL, svs + (size_t)h * sL, (size_t)nrows * 2u);
        memcpy(dv8 + (size_t)h * dL * 256u, sv8 + (size_t)h * sL * 256u, (size_t)nrows * 256u);
    }
    const uint8_t *svf = (const uint8_t *)sVf.contents; uint8_t *dvf = (uint8_t *)dVf.contents;
    for (uint32_t b = 0u; b < 8u; b++) {
        memcpy(dvf + (size_t)b * dL * 64u, svf + (size_t)b * sL * 64u, (size_t)nrows * 64u);
    }
}

static int ensureSlotKv(id<MTLDevice> dev, Rank64 *R, int s, uint32_t need_ctx, uint32_t keep_rows, int allow_shrink) {
    if (s < 0 || s >= g_num_slots) return -1;
    Tp2Slot *S = &g_slots[s];
    uint32_t new_Lmax = chooseSlotLmax(need_ctx);
    if (new_Lmax < need_ctx) return -1;
    if (!allow_shrink && S->Lmax >= need_ctx && S->Lmax > 0u) return 0;
    if (allow_shrink && S->Lmax == new_Lmax && S->Lmax > 0u) return 0;
    waitM4PendingCommitCPU();
    uint32_t old_Lmax = S->Lmax;
    uint32_t max_copy = (old_Lmax < new_Lmax) ? old_Lmax : new_Lmax;
    uint32_t copy_n = (old_Lmax > 0u && keep_rows > 0u) ? (keep_rows < max_copy ? keep_rows : max_copy) : 0u;
    double t0 = now_us();
    id<MTLBuffer> nK8[TP2_NLAYERS], nKS[TP2_NLAYERS], nV8[TP2_NLAYERS], nVS[TP2_NLAYERS], nVf[TP2_NLAYERS];
    int attn_idx[TP2_NLAYERS], n_attn = 0;
    for (int i = 0; i < R->n_layers; i++) {
        if (!R->L[i].is_attn) continue;
        attn_idx[n_attn++] = i;
        nK8[i] = allocBuf(dev, (size_t)2 * 256u * new_Lmax);
        nKS[i] = allocBuf(dev, (size_t)2 * new_Lmax * 2u);
        nV8[i] = allocBuf(dev, (size_t)2 * new_Lmax * 256u);
        nVS[i] = allocBuf(dev, (size_t)2 * new_Lmax * 2u);
        nVf[i] = allocBuf(dev, (size_t)2 * new_Lmax * 256u);
    }
    if (copy_n > 0u) {
        const int *ai_p = attn_idx;
        id<MTLBuffer> __strong *nK8p = nK8, *nKSp = nKS, *nV8p = nV8, *nVSp = nVS, *nVfp = nVf;
        dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply((size_t)n_attn, par_q, ^(size_t k) {
            int i = ai_p[k];
            copyKvRangeLayer(S->K8[i], S->KS[i], S->V8[i], S->VS[i], S->Vf[i], old_Lmax,
                             nK8p[i], nKSp[i], nV8p[i], nVSp[i], nVfp[i], new_Lmax, copy_n);
        });
    }
    if (@available(macOS 26.0, *)) {
        if (g_m4.ready && g_m4.rs) {
            for (int k = 0; k < n_attn; k++) {
                int i = attn_idx[k];
                m4RemoveBuf(g_m4.rs, S->K8[i]); m4RemoveBuf(g_m4.rs, S->KS[i]);
                m4RemoveBuf(g_m4.rs, S->V8[i]); m4RemoveBuf(g_m4.rs, S->VS[i]); m4RemoveBuf(g_m4.rs, S->Vf[i]);
                m4AddBuf(g_m4.rs, nK8[i]); m4AddBuf(g_m4.rs, nKS[i]);
                m4AddBuf(g_m4.rs, nV8[i]); m4AddBuf(g_m4.rs, nVS[i]); m4AddBuf(g_m4.rs, nVf[i]);
            }
            [g_m4.rs commit];
        }
    }
    for (int k = 0; k < n_attn; k++) {
        int i = attn_idx[k];
        S->K8[i] = nK8[i]; S->KS[i] = nKS[i]; S->V8[i] = nV8[i]; S->VS[i] = nVS[i]; S->Vf[i] = nVf[i];
        if (s == g_active_slot) {
            R->L[i].K8 = nK8[i]; R->L[i].KS = nKS[i]; R->L[i].V8 = nV8[i]; R->L[i].VS = nVS[i]; R->L[i].Vf = nVf[i];
        }
    }
    S->Lmax = new_Lmax;
    if (s == g_active_slot) R->Lmax = new_Lmax;
    printf("SLOT R%d s=%d KV %u -> %u (keep=%u) in %.1f ms\n",
           R->rank, s, old_Lmax, new_Lmax, copy_n, (now_us() - t0) / 1e3);
    fflush(stdout);
    return 0;
}

static int freeSlotKv(id<MTLCommandQueue> q, PipeT *P, PipeT *P8, Rank64 *R, int s) {
    if (s < 0 || s >= g_num_slots) return -1;
    flushPendingCommit(q, P, P8, R);
    Tp2Slot *S = &g_slots[s];
    if (@available(macOS 26.0, *)) {
        if (g_m4.ready && g_m4.rs) {
            for (int i = 0; i < R->n_layers; i++) {
                if (!R->L[i].is_attn) continue;
                m4RemoveBuf(g_m4.rs, S->K8[i]); m4RemoveBuf(g_m4.rs, S->KS[i]);
                m4RemoveBuf(g_m4.rs, S->V8[i]); m4RemoveBuf(g_m4.rs, S->VS[i]); m4RemoveBuf(g_m4.rs, S->Vf[i]);
            }
            [g_m4.rs commit];
        }
    }
    uint32_t old_Lmax = S->Lmax;
    for (int i = 0; i < R->n_layers; i++) {
        if (!R->L[i].is_attn) {
            if (S->gdn_CS[i]) memset(S->gdn_CS[i].contents, 0, S->gdn_CS[i].length);
            if (S->gdn_S[i])  memset(S->gdn_S[i].contents, 0, S->gdn_S[i].length);
        } else {
            S->K8[i] = nil; S->KS[i] = nil; S->V8[i] = nil; S->VS[i] = nil; S->Vf[i] = nil;
            if (s == g_active_slot) {
                R->L[i].K8 = nil; R->L[i].KS = nil; R->L[i].V8 = nil; R->L[i].VS = nil; R->L[i].Vf = nil;
            }
        }
    }
    S->Lmax = 0u;
    if (s == g_active_slot) R->Lmax = 0u;
    if (g_gd.ready) {
        for (int k = 0; k < 2048; k++) S->d_slot_pos[k] = -1;
        if (s == g_active_slot) {
            for (int k = 0; k < 2048; k++) g_gd.slot_pos[k] = -1;
        }
        for (int k = 0; k < 4; k++) if (g_gd.pre_kv_slot[k] == s) g_gd.pre_kv_slot[k] = -1;
    }
    if (old_Lmax > 0u) {
        printf("SLOT R%d s=%d freed KV (%u -> 0)\n", R->rank, s, old_Lmax);
        fflush(stdout);
    }
    return 0;
}

static int selectSlot(id<MTLDevice> dev, id<MTLCommandQueue> q, PipeT *P, PipeT *P8, Rank64 *R,
                      int s, uint32_t need_ctx, uint32_t keep_rows, int allow_shrink) {
    if (s < 0 || s >= g_num_slots) return -1;
    if (s != g_active_slot) {
        flushPendingCommit(q, P, P8, R);
        Tp2Slot *oldS = &g_slots[g_active_slot];
        oldS->last_T = R->last_T;
        if (g_gd.ready) memcpy(oldS->d_slot_pos, g_gd.slot_pos, sizeof(oldS->d_slot_pos));
        g_active_slot = s;
        Tp2Slot *newS = &g_slots[s];
        R->Lmax = newS->Lmax;
        R->last_T = newS->last_T;
        for (int i = 0; i < R->n_layers; i++) {
            if (!R->L[i].is_attn) {
                R->L[i].CS       = newS->gdn_CS[i];
                R->L[i].S        = newS->gdn_S[i];
                R->L[i].pend_qkv = newS->gdn_pqkv[i];
                R->L[i].pend_kh  = newS->gdn_pkh[i];
                R->L[i].pend_dec = newS->gdn_pdec[i];
                R->L[i].pend_U   = newS->gdn_pU[i];
            } else {
                R->L[i].K8 = newS->K8[i]; R->L[i].KS = newS->KS[i];
                R->L[i].V8 = newS->V8[i]; R->L[i].VS = newS->VS[i]; R->L[i].Vf = newS->Vf[i];
            }
        }
        if (g_gd.ready) {
            for (int l = 0; l < 5; l++) {
                g_gd.L[l].ring_K = newS->d_ring_K[l];
                g_gd.L[l].ring_V = newS->d_ring_V[l];
            }
            g_gd.last_taps_rank = newS->d_last_taps;
            memcpy(g_gd.slot_pos, newS->d_slot_pos, sizeof(g_gd.slot_pos));
        }
    }
    if (need_ctx > 0u) {
        flushPendingCommit(q, P, P8, R);
        if (ensureSlotKv(dev, R, s, need_ctx, keep_rows, allow_shrink) != 0) return -2;
    }
    return 0;
}

static int saveSysSnap(id<MTLCommandQueue> q, PipeT *P, PipeT *P8, Rank64 *R, int s, uint32_t pos) {
    if (s < 0 || s >= g_num_slots) return -1;
    flushPendingCommit(q, P, P8, R);
    Tp2Slot *S = &g_slots[s];
    // Pick existing entry with matching pos, else first unused entry, else LRU oldest entry
    int idx = -1;
    for (int k = 0; k < TP2_MAX_SYS_SNAPS; k++) {
        if (g_sys_snaps[k].valid && g_sys_snaps[k].pos == pos) { idx = k; break; }
    }
    if (idx < 0) {
        for (int k = 0; k < TP2_MAX_SYS_SNAPS; k++) {
            if (!g_sys_snaps[k].valid) { idx = k; break; }
        }
    }
    if (idx < 0) {
        idx = 0;
        for (int k = 1; k < TP2_MAX_SYS_SNAPS; k++) {
            if (g_sys_snaps[k].lru_seq < g_sys_snaps[idx].lru_seq) idx = k;
        }
    }
    Tp2SysSnap *sn = &g_sys_snaps[idx];
    for (int i = 0; i < R->n_layers; i++) {
        if (R->L[i].is_attn) continue;
        if (!sn->gdn_CS[i]) {
            sn->gdn_CS[i] = (uint8_t *)malloc(TP2_GDN_CS_BYTES);
            sn->gdn_S[i]  = (uint8_t *)malloc(TP2_GDN_S_BYTES);
        }
        memcpy(sn->gdn_CS[i], S->gdn_CS[i].contents, TP2_GDN_CS_BYTES);
        memcpy(sn->gdn_S[i],  S->gdn_S[i].contents,  TP2_GDN_S_BYTES);
    }
    if (g_gd.ready) {
        const size_t ring_b = (size_t)4 * 2056u * 128u * 2u;
        for (int l = 0; l < 5; l++) {
            if (!sn->d_ring_K[l]) {
                sn->d_ring_K[l] = (uint8_t *)malloc(ring_b);
                sn->d_ring_V[l] = (uint8_t *)malloc(ring_b);
            }
            memcpy(sn->d_ring_K[l], S->d_ring_K[l].contents, ring_b);
            memcpy(sn->d_ring_V[l], S->d_ring_V[l].contents, ring_b);
        }
        if (s == g_active_slot) memcpy(sn->d_slot_pos, g_gd.slot_pos, sizeof(sn->d_slot_pos));
        else                    memcpy(sn->d_slot_pos, S->d_slot_pos, sizeof(sn->d_slot_pos));
        sn->has_draft = 1;
    }
    sn->pos = pos;
    sn->lru_seq = ++g_sys_snap_seq;
    sn->valid = 1;
    printf("SLOT R%d saved local 'system' snapshot[%d] from s=%d at pos=%u\n", R->rank, idx, s, pos);
    fflush(stdout);
    return 0;
}

static int cloneSlot(id<MTLDevice> dev, id<MTLCommandQueue> q, PipeT *P, PipeT *P8, Rank64 *R,
                     int src, int dst, uint32_t n_tokens, uint32_t need_ctx, int use_sys) {
    if (src < 0 || src >= g_num_slots || dst < 0 || dst >= g_num_slots || src == dst) return -1;
    flushPendingCommit(q, P, P8, R);
    Tp2Slot *Src = &g_slots[src];
    Tp2Slot *Dst = &g_slots[dst];
    if (Src->Lmax < n_tokens) return -2;
    Tp2SysSnap *sn = NULL;
    if (use_sys) {
        for (int k = 0; k < TP2_MAX_SYS_SNAPS; k++) {
            if (g_sys_snaps[k].valid && g_sys_snaps[k].pos == n_tokens) {
                sn = &g_sys_snaps[k];
                sn->lru_seq = ++g_sys_snap_seq;
                break;
            }
        }
        if (!sn) return -3;
    }
    uint32_t req_ctx = (need_ctx > n_tokens) ? need_ctx : n_tokens;
    if (ensureSlotKv(dev, R, dst, req_ctx, 0u, 0) != 0) return -4;

    double t0 = now_us();
    // Parallel KV copy [0..n_tokens) across all 16 Attn layers
    int attn_idx[TP2_NLAYERS], n_attn = 0;
    for (int i = 0; i < R->n_layers; i++) if (R->L[i].is_attn) attn_idx[n_attn++] = i;
    const int *ai_p = attn_idx;
    uint32_t sL = Src->Lmax, dL = Dst->Lmax;
    dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)n_attn, par_q, ^(size_t k) {
        int i = ai_p[k];
        copyKvRangeLayer(Src->K8[i], Src->KS[i], Src->V8[i], Src->VS[i], Src->Vf[i], sL,
                         Dst->K8[i], Dst->KS[i], Dst->V8[i], Dst->VS[i], Dst->Vf[i], dL, n_tokens);
    });
    // Copy GDN (from matched sys snap if use_sys else from Src)
    for (int i = 0; i < R->n_layers; i++) {
        if (R->L[i].is_attn) continue;
        if (use_sys) {
            memcpy(Dst->gdn_CS[i].contents, sn->gdn_CS[i], TP2_GDN_CS_BYTES);
            memcpy(Dst->gdn_S[i].contents,  sn->gdn_S[i],  TP2_GDN_S_BYTES);
        } else {
            memcpy(Dst->gdn_CS[i].contents, Src->gdn_CS[i].contents, TP2_GDN_CS_BYTES);
            memcpy(Dst->gdn_S[i].contents,  Src->gdn_S[i].contents,  TP2_GDN_S_BYTES);
        }
    }
    // Copy GPU drafter ring
    if (g_gd.ready) {
        const size_t ring_b = (size_t)4 * 2056u * 128u * 2u;
        if (use_sys && sn->has_draft) {
            for (int l = 0; l < 5; l++) {
                memcpy(Dst->d_ring_K[l].contents, sn->d_ring_K[l], ring_b);
                memcpy(Dst->d_ring_V[l].contents, sn->d_ring_V[l], ring_b);
            }
            memcpy(Dst->d_slot_pos, sn->d_slot_pos, sizeof(Dst->d_slot_pos));
        } else {
            if (src == g_active_slot) memcpy(Src->d_slot_pos, g_gd.slot_pos, sizeof(Src->d_slot_pos));
            for (int l = 0; l < 5; l++) {
                memcpy(Dst->d_ring_K[l].contents, Src->d_ring_K[l].contents, ring_b);
                memcpy(Dst->d_ring_V[l].contents, Src->d_ring_V[l].contents, ring_b);
            }
            memcpy(Dst->d_slot_pos, Src->d_slot_pos, sizeof(Dst->d_slot_pos));
        }
        if (dst == g_active_slot) memcpy(g_gd.slot_pos, Dst->d_slot_pos, sizeof(g_gd.slot_pos));
        for (int k = 0; k < 4; k++) if (g_gd.pre_kv_slot[k] == dst) g_gd.pre_kv_slot[k] = -1;
    }
    printf("SLOT R%d clone s=%d -> s=%d (%u tok, use_sys=%d, dL=%u) in %.2f ms\n",
           R->rank, src, dst, n_tokens, use_sys, dL, (now_us() - t0) / 1e3);
    fflush(stdout);
    return 0;
}

static void commitSlotPairM4(id<MTLCommandQueue> q, PipeT *P8, Rank64 *R,
                             int sa, uint32_t p0A, const TreeGDNPrm *tpA, int doA,
                             int sb, uint32_t p0B, const TreeGDNPrm *tpB, int doB) {
    if (@available(macOS 26.0, *)) {
        if (g_m4.ready && P8) {
            waitM4PendingCommitCPU();
            [g_m4.alloc[2] reset];
            [g_m4.cb[2] beginCommandBufferWithAllocator:g_m4.alloc[2]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[2] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[2]];
                M4Enc m = {e, g_m4.at[2], (uint8_t *)g_m4.cbuf[2].contents, g_m4.cbuf[2].gpuAddress, 0u};
                for (int b = 0; b < 2; b++) {
                    if ((b == 0 && !doA) || (b == 1 && !doB)) continue;
                    Tp2Slot *S = (b == 0) ? &g_slots[sa] : &g_slots[sb];
                    const TreeGDNPrm *tp = (b == 0) ? tpA : tpB;
                    uint32_t p0_cm = (b == 0) ? p0A : p0B;
                    uint32_t lm_cm = S->Lmax;
                    uint32_t o_tp = (m.coff + 15u) & ~15u; memcpy(m.cp + o_tp, tp, sizeof(*tp)); m.coff = o_tp + (uint32_t)sizeof(*tp);
                    uint32_t o_p0 = (m.coff + 15u) & ~15u; memcpy(m.cp + o_p0, &p0_cm, 4); m.coff = o_p0 + 4u;
                    uint32_t o_lm = (m.coff + 15u) & ~15u; memcpy(m.cp + o_lm, &lm_cm, 4); m.coff = o_lm + 4u;
                    uint64_t gpu_tp = m.cgpu + (uint64_t)o_tp, gpu_p0 = m.cgpu + (uint64_t)o_p0, gpu_lm = m.cgpu + (uint64_t)o_lm;
                    for (int i = 0; i < R->n_layers; i++) {
                        if (!R->L[i].is_attn) {
                            [m.e setComputePipelineState:P8->g_conv_c];
                            m4Buf(&m, S->gdn_pqkv[i], 0, 0); m4Buf(&m, S->gdn_CS[i], 0, 1);
                            [m.at setAddress:gpu_tp atIndex:2];
                            [m.e dispatchThreadgroups:MTLSizeMake((5120u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [m.e setComputePipelineState:P8->g_rec_c];
                            m4Buf(&m, S->gdn_pkh[i], 0, 0); m4Buf(&m, S->gdn_pdec[i], 0, 1);
                            m4Buf(&m, S->gdn_pU[i], 0, 2); m4Buf(&m, S->gdn_S[i], 0, 3);
                            [m.at setAddress:gpu_tp atIndex:4];
                            [m.e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [m.e setComputePipelineState:P8->a_comp];
                            m4Buf(&m, S->K8[i], 0, 0); m4Buf(&m, S->KS[i], 0, 1);
                            m4Buf(&m, S->V8[i], 0, 2); m4Buf(&m, S->VS[i], 0, 3);
                            [m.at setAddress:gpu_tp atIndex:4];
                            [m.at setAddress:gpu_p0 atIndex:5];
                            [m.at setAddress:gpu_lm atIndex:6];
                            m4Buf(&m, S->Vf[i], 0, 7);
                            [m.e dispatchThreadgroups:MTLSizeMake(256, 2, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        }
                    }
                }
                [e endEncoding];
            }
            [g_m4.cb[2] endCommandBuffer];
            uint64_t ev_cm = ++P8->spin_val;
            id<MTL4CommandBuffer> cbcm = g_m4.cb[2];
            [g_m4.q4 commit:&cbcm count:1];
            [g_m4.q4 signalEvent:P8->spin_ev value:ev_cm];
            while (P8->spin_ev.signaledValue < ev_cm) {}
            return;
        }
    }
    (void)q;
}

typedef struct { float val; uint32_t tok; } BestTok;
_Static_assert(sizeof(BestTok) == 8, "BestTok must be 8 bytes");

static inline void bt_sift_down(BestTok *h, int k, int i) {
    BestTok x = h[i];
    for (;;) {
        int l = 2 * i + 1;
        if (l >= k) break;
        int r = l + 1;
        int sm = (r < k && (h[r].val < h[l].val || (h[r].val == h[l].val && h[r].tok > h[l].tok))) ? r : l;
        if (x.val < h[sm].val || (x.val == h[sm].val && x.tok > h[sm].tok)) break;
        h[i] = h[sm];
        i = sm;
    }
    h[i] = x;
}

// Two-pass exact NEON top-K: Pass 1 finds max16 (pure vmaxq_f16); Pass 2 filters >= max16 - 5.0 (99.97% skip -> 3x faster!).
// Falls back cleanly to full heap scan if < K items exceed threshold. Sorted descending by val, ascending by global tok on ties.
static void neonHalfTopK(const float16_t *row, uint32_t vbase, int V, int K, BestTok *out) {
    if (K > V) K = V;
    // Fast 2-pass path for small K (drafter K=16, sampled K<=64):
    if (K <= 64 && V >= 256) {
        float16x8_t m0 = vdupq_n_f16((float16_t)-65504.0f), m1 = m0, m2 = m0, m3 = m0;
        int i = 0, V32 = V - 31;
        for (; i < V32; i += 32) {
            m0 = vmaxq_f16(m0, vld1q_f16(row + i));
            m1 = vmaxq_f16(m1, vld1q_f16(row + i + 8));
            m2 = vmaxq_f16(m2, vld1q_f16(row + i + 16));
            m3 = vmaxq_f16(m3, vld1q_f16(row + i + 24));
        }
        float16_t max16 = vmaxvq_f16(vmaxq_f16(vmaxq_f16(m0, m1), vmaxq_f16(m2, m3)));
        for (; i < V; i++) if (row[i] > max16) max16 = row[i];
        float cut = (float)max16 - 2.5f;
        float16_t cut16 = (float16_t)cut;
        float16x8_t vcut = vdupq_n_f16(cut16);
        BestTok cand[512];
        int nc = 0, overflow = 0;
        int j = 0, V64 = V - 63;
        for (; j < V64; j += 64) {
            uint16x8_t f0 = vorrq_u16(
                vorrq_u16(vcgeq_f16(vld1q_f16(row + j),      vcut), vcgeq_f16(vld1q_f16(row + j + 8),  vcut)),
                vorrq_u16(vcgeq_f16(vld1q_f16(row + j + 16), vcut), vcgeq_f16(vld1q_f16(row + j + 24), vcut))
            );
            uint16x8_t f1 = vorrq_u16(
                vorrq_u16(vcgeq_f16(vld1q_f16(row + j + 32), vcut), vcgeq_f16(vld1q_f16(row + j + 40), vcut)),
                vorrq_u16(vcgeq_f16(vld1q_f16(row + j + 48), vcut), vcgeq_f16(vld1q_f16(row + j + 56), vcut))
            );
            uint64x2_t f64 = vreinterpretq_u64_u16(vorrq_u16(f0, f1));
            if (__builtin_expect((vgetq_lane_u64(f64, 0) | vgetq_lane_u64(f64, 1)) != 0ull, 0)) {
                for (int u = 0; u < 64; u++) {
                    float16_t vh = row[j + u];
                    if (vh >= cut16) {
                        if (nc < 512) {
                            cand[nc].val = (float)vh;
                            cand[nc].tok = vbase + (uint32_t)(j + u);
                            nc++;
                        } else {
                            overflow = 1;
                            break;
                        }
                    }
                }
                if (overflow) break;
            }
        }
        if (!overflow) {
            for (; j < V; j++) {
                if (row[j] >= cut16) {
                    if (nc < 512) {
                        cand[nc].val = (float)row[j];
                        cand[nc].tok = vbase + (uint32_t)j;
                        nc++;
                    } else { overflow = 1; break; }
                }
            }
        }
        if (!overflow && nc >= K) {
            // Exact partial insertion sort of nc (<=256) candidates -> out[0..K-1]
            for (int a = 0; a < K; a++) {
                int best_i = a;
                for (int b = a + 1; b < nc; b++) {
                    if (cand[b].val > cand[best_i].val ||
                        (cand[b].val == cand[best_i].val && cand[b].tok < cand[best_i].tok)) {
                        best_i = b;
                    }
                }
                BestTok tmp = cand[a]; cand[a] = cand[best_i]; cand[best_i] = tmp;
                out[a] = cand[a];
            }
            return;
        }
    }
    for (int i = 0; i < K; i++) {
        out[i].val = (float)row[i];
        out[i].tok = vbase + (uint32_t)i;
    }
    for (int i = K / 2 - 1; i >= 0; i--) bt_sift_down(out, K, i);

    float thresh = out[0].val;
    float16x8_t vth = vdupq_n_f16((float16_t)thresh);
    int i = K;
    while (i < V && (i & 7)) {
        float v = (float)row[i];
        uint32_t tid = vbase + (uint32_t)i;
        if (v > thresh || (v == thresh && tid < out[0].tok)) {
            out[0].val = v; out[0].tok = tid;
            bt_sift_down(out, K, 0);
            thresh = out[0].val;
            vth = vdupq_n_f16((float16_t)thresh);
        }
        i++;
    }
    int V64 = V - 63;
    for (; i < V64; i += 64) {
        uint16x8_t m0 = vorrq_u16(
            vorrq_u16(vcgeq_f16(vld1q_f16(row + i),      vth), vcgeq_f16(vld1q_f16(row + i + 8),  vth)),
            vorrq_u16(vcgeq_f16(vld1q_f16(row + i + 16), vth), vcgeq_f16(vld1q_f16(row + i + 24), vth))
        );
        uint16x8_t m1 = vorrq_u16(
            vorrq_u16(vcgeq_f16(vld1q_f16(row + i + 32), vth), vcgeq_f16(vld1q_f16(row + i + 40), vth)),
            vorrq_u16(vcgeq_f16(vld1q_f16(row + i + 48), vth), vcgeq_f16(vld1q_f16(row + i + 56), vth))
        );
        uint64x2_t m64 = vreinterpretq_u64_u16(vorrq_u16(m0, m1));
        if (__builtin_expect((vgetq_lane_u64(m64, 0) | vgetq_lane_u64(m64, 1)) != 0ull, 0)) {
            for (int j = 0; j < 64; j++) {
                float v = (float)row[i + j];
                uint32_t tid = vbase + (uint32_t)(i + j);
                if (v > thresh || (v == thresh && tid < out[0].tok)) {
                    out[0].val = v; out[0].tok = tid;
                    bt_sift_down(out, K, 0);
                    thresh = out[0].val;
                    vth = vdupq_n_f16((float16_t)thresh);
                }
            }
        }
    }
    for (; i < V; i++) {
        float v = (float)row[i];
        uint32_t tid = vbase + (uint32_t)i;
        if (v > thresh || (v == thresh && tid < out[0].tok)) {
            out[0].val = v; out[0].tok = tid;
            bt_sift_down(out, K, 0);
            thresh = out[0].val;
        }
    }
    for (int a = 1; a < K; a++) {
        BestTok key = out[a];
        int b = a - 1;
        while (b >= 0 && (out[b].val < key.val || (out[b].val == key.val && out[b].tok > key.tok))) {
            out[b + 1] = out[b];
            b--;
        }
        out[b + 1] = key;
    }
}

static void localHeadTopKBuf(const _Float16 *y, int64_t yst, int rank, int T, int K, BestTok *out_flat) {
    uint32_t vbase = (rank == 0) ? 0u : (uint32_t)TP2_V_HALF;
    if (T >= 4) {
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply((size_t)T, q, ^(size_t t) {
            const float16_t *row = (const float16_t *)(y + t * (size_t)yst);
            neonHalfTopK(row, vbase, (int)TP2_V_HALF, K, out_flat + t * (size_t)K);
        });
    } else {
        for (int t = 0; t < T; t++) {
            const float16_t *row = (const float16_t *)(y + (size_t)t * yst);
            neonHalfTopK(row, vbase, (int)TP2_V_HALF, K, out_flat + (size_t)t * (size_t)K);
        }
    }
}

// Merge two sorted K-element half-vocab top-K arrays into exact global top-K (descending val, ascending tok).
static void mergeTopKRow(const BestTok *a, const BestTok *b, int K, uint32_t *out_ids, float *out_vals, BestTok *out_best) {
    int ia = 0, ib = 0;
    for (int o = 0; o < K; o++) {
        BestTok pick;
        if (ia < K && (ib >= K || a[ia].val > b[ib].val || (a[ia].val == b[ib].val && a[ia].tok < b[ib].tok))) {
            pick = a[ia++];
        } else {
            pick = b[ib++];
        }
        out_ids[o] = pick.tok;
        out_vals[o] = pick.val;
        if (o == 0 && out_best) *out_best = pick;
    }
}

static inline void neonRowArgmax(const float16_t *row, uint32_t vbase, BestTok *dst) {
    float16x8_t v0 = vdupq_n_f16((float16_t)-65504.0f);
    float16x8_t v1 = v0, v2 = v0, v3 = v0;
    for (uint32_t v = 0; v < TP2_V_HALF; v += 32u) {
        v0 = vmaxq_f16(v0, vld1q_f16(row + v));
        v1 = vmaxq_f16(v1, vld1q_f16(row + v + 8u));
        v2 = vmaxq_f16(v2, vld1q_f16(row + v + 16u));
        v3 = vmaxq_f16(v3, vld1q_f16(row + v + 24u));
    }
    float16_t best16 = vmaxvq_f16(vmaxq_f16(vmaxq_f16(v0, v1), vmaxq_f16(v2, v3)));
    float16x8_t vbest = vdupq_n_f16(best16);
    uint32_t bi = 0;
    for (uint32_t v = 0; v < TP2_V_HALF; v += 32u) {
        uint16x8_t m = vorrq_u16(
            vorrq_u16(vceqq_f16(vld1q_f16(row + v), vbest), vceqq_f16(vld1q_f16(row + v + 8u), vbest)),
            vorrq_u16(vceqq_f16(vld1q_f16(row + v + 16u), vbest), vceqq_f16(vld1q_f16(row + v + 24u), vbest)));
        if (__builtin_expect(vmaxvq_u16(m) != 0, 0)) {
            for (uint32_t k = 0; k < 32u; k++) {
                if (row[v + k] == best16) { bi = vbase + v + k; goto found_tok; }
            }
        }
    }
found_tok:
    dst->val = (float)best16;
    dst->tok = bi;
}

static void localHeadArgmaxBuf(const _Float16 *y, int64_t yst, int rank, int T, BestTok out[TP2_MAX_T]) {
    uint32_t vbase = (rank == 0) ? 0u : (uint32_t)TP2_V_HALF;
    if (T >= 4) {
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply((size_t)T, q, ^(size_t t) {
            neonRowArgmax((const float16_t *)(y + t * (size_t)yst), vbase, &out[t]);
        });
    } else {
        for (int t = 0; t < T; t++) {
            neonRowArgmax((const float16_t *)(y + (size_t)t * yst), vbase, &out[t]);
        }
    }
}

static void localHeadArgmax(Rank64 *R, int T, BestTok out[TP2_MAX_T]) {
    localHeadArgmaxBuf((const _Float16 *)CAI.buf_addr(R->head_y), R->head_yst, R->rank, T, out);
}

// ---- Idle-Gated GPU Clock Keep-Alive (0% GPU when idle >2s, peak clocks during active decode!) ---------------------
static pthread_mutex_t g_ka_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_ka_cv = PTHREAD_COND_INITIALIZER;
static _Atomic int g_ka_stop = 0;
static _Atomic uint64_t g_ka_until_us = 0;

static void kaTouch(void) {
    if (g_ka_mode == 0) return;
    uint64_t until = (uint64_t)now_us() + 2000000ULL;
    uint64_t prev = atomic_exchange_explicit(&g_ka_until_us, until, memory_order_release);
    if ((uint64_t)now_us() >= prev) {
        pthread_mutex_lock(&g_ka_mu);
        pthread_cond_signal(&g_ka_cv);
        pthread_mutex_unlock(&g_ka_mu);
    }
}

typedef struct { id<MTLCommandQueue> q; id<MTLComputePipelineState> pso; id<MTLBuffer> buf; } KAArgs;
static void *kaThread(void *arg) {
    KAArgs *a = (KAArgs *)arg;
    @autoreleasepool {
        // Keep-alive (g_ka_n x 20): holds peak GPU clocks across inter-layer RDMA micro-gaps with low CB commit rate!
        uint32_t n = g_ka_n;
        id<MTLCommandBuffer> prev = nil;
        while (!atomic_load_explicit(&g_ka_stop, memory_order_acquire)) {
            if ((uint64_t)now_us() >= atomic_load_explicit(&g_ka_until_us, memory_order_acquire)) {
                if (prev) { [prev waitUntilCompleted]; prev = nil; }
                pthread_mutex_lock(&g_ka_mu);
                while (!atomic_load_explicit(&g_ka_stop, memory_order_acquire) &&
                       (uint64_t)now_us() >= atomic_load_explicit(&g_ka_until_us, memory_order_acquire)) {
                    pthread_cond_wait(&g_ka_cv, &g_ka_mu);
                }
                pthread_mutex_unlock(&g_ka_mu);
                continue;
            }
            if (g_ka_mode == 2 && atomic_load_explicit(&g_gpu_busy, memory_order_acquire) != 0) {
                if (prev) { [prev waitUntilCompleted]; prev = nil; }
                usleep(200);
                continue;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:a->pso];
            [enc setBuffer:a->buf offset:0 atIndex:0];
            [enc setBytes:&n length:4 atIndex:1];
            for (int k = 0; k < 20; k++) [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding]; [cb commit];
            if (prev) [prev waitUntilCompleted];
            prev = cb;
        }
        if (prev) [prev waitUntilCompleted];
    }
    return NULL;
}

// ---- Persistent Low-Latency 8-Slot Ring ANE Background Worker (zero-gap ANE || GPU || RDMA in OP_PREFILL128/256) ---
typedef struct {
    void *bind_ptr;
    int is_pair;
    const _Float16 *src, *src_b;
    _Float16 *dst, *dst_b;
    _Float16 *ane_x, *ane_xb;
    const _Float16 *ane_y, *ane_yb;
    int64_t xst;
    int64_t yst;
    int layer_i;
    double job_us;
} AneJob;

typedef struct {
    pthread_t thr;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    AneJob ring[16];
    uint64_t enq_seq;
    _Atomic uint64_t prod_seq;
    _Atomic uint64_t done_seq;
    _Atomic int sleeping;
    _Atomic int stop;
    char err[2048];
    int rc;
} AneWorker;

static AneWorker g_ane;
static int g_ane_started = 0;
static int g_prof = 0;          // TP2_PROFILE=1 (every 8 calls) or 2 (every call), 0 = off (zero overhead)
static uint64_t g_prof_cnt = 0;

static void *aneWorkerLoop(void *arg) {
    AneWorker *w = (AneWorker *)arg;
    uint64_t cons = 0;
    for (;;) {
        uint64_t prod = atomic_load_explicit(&w->prod_seq, memory_order_acquire);
        if (prod == cons) {
            int spun = 0;
            while (spun < 8000) {
                prod = atomic_load_explicit(&w->prod_seq, memory_order_acquire);
                if (prod != cons || atomic_load_explicit(&w->stop, memory_order_acquire)) break;
                spun++;
            }
            if (prod == cons) {
                pthread_mutex_lock(&w->mu);
                atomic_store_explicit(&w->sleeping, 1, memory_order_seq_cst);
                while ((prod = atomic_load_explicit(&w->prod_seq, memory_order_seq_cst)) == cons &&
                       !atomic_load_explicit(&w->stop, memory_order_acquire)) {
                    pthread_cond_wait(&w->cv, &w->mu);
                }
                atomic_store_explicit(&w->sleeping, 0, memory_order_relaxed);
                pthread_mutex_unlock(&w->mu);
            }
        }
        if (prod == cons && atomic_load_explicit(&w->stop, memory_order_acquire)) break;
        while (cons < prod) {
            AneJob *j = &w->ring[cons & 15u];
            if (j->is_pair == 3) {
                // Pre-packed in dedicated slot: zero CPU pack/unpack gap between ANE runs!
            } else if (j->is_pair == 2) {
                if (j->src) packPair128ToANE(j->src, j->ane_x, j->ane_xb, j->xst);
            } else {
                if (j->src) packToANE(j->src, j->ane_x, j->xst, TP2_PF_T);
                if (j->is_pair && j->src_b) packToANE(j->src_b, j->ane_xb, j->xst, TP2_PF_T);
            }
            void *b = j->bind_ptr;
            w->err[0] = 0;
            double ta0 = g_prof ? now_us() : 0.0;
            int rc = CAI.run(1, &b, NULL, w->err, sizeof w->err);
            j->job_us = g_prof ? (now_us() - ta0) : 0.0;
            if (rc != 0) w->rc = rc;
            else if (j->is_pair == 3) {
                // Caller reads ya/yb directly from dedicated slot!
            } else if (j->is_pair == 2) {
                if (j->dst) unpackPairANE128(j->ane_y, j->ane_yb, j->yst, j->dst);
            } else {
                if (j->dst) unpackFromANE(j->ane_y, j->yst, j->dst, TP2_PF_T);
                if (j->is_pair && j->dst_b) unpackFromANE(j->ane_yb, j->yst, j->dst_b, TP2_PF_T);
            }
            cons++;
            atomic_store_explicit(&w->done_seq, cons, memory_order_release);
        }
    }
    return NULL;
}

static void aneWorkerStart(void) {
    if (g_ane_started) return;
    memset(&g_ane, 0, sizeof g_ane);
    pthread_mutex_init(&g_ane.mu, NULL);
    pthread_cond_init(&g_ane.cv, NULL);
    pthread_create(&g_ane.thr, NULL, aneWorkerLoop, &g_ane);
    g_ane_started = 1;
}

static void aneWorkerStop(void) {
    if (!g_ane_started) return;
    pthread_mutex_lock(&g_ane.mu);
    atomic_store_explicit(&g_ane.stop, 1, memory_order_seq_cst);
    pthread_cond_signal(&g_ane.cv);
    pthread_mutex_unlock(&g_ane.mu);
    pthread_join(g_ane.thr, NULL);
    g_ane_started = 0;
}

static inline uint64_t aneEnqueue(void *bind_ptr, const _Float16 *src, _Float16 *dst,
                                  void *ane_x, void *ane_y, int64_t xst, int64_t yst, int layer_i) {
    uint64_t seq = g_ane.enq_seq;
    AneJob *j = &g_ane.ring[seq & 15u];
    j->bind_ptr = bind_ptr;
    j->is_pair = 0;
    j->src = src; j->src_b = NULL;
    j->dst = dst; j->dst_b = NULL;
    j->ane_x = (_Float16 *)CAI.buf_addr(ane_x); j->ane_xb = NULL;
    j->ane_y = (const _Float16 *)CAI.buf_addr(ane_y); j->ane_yb = NULL;
    j->xst = xst;
    j->yst = yst;
    j->layer_i = layer_i;
    j->job_us = 0.0;
    uint64_t next = seq + 1;
    g_ane.enq_seq = next;
    atomic_store_explicit(&g_ane.prod_seq, next, memory_order_seq_cst);
    if (atomic_load_explicit(&g_ane.sleeping, memory_order_seq_cst)) {
        pthread_mutex_lock(&g_ane.mu);
        pthread_cond_signal(&g_ane.cv);
        pthread_mutex_unlock(&g_ane.mu);
    }
    return next;
}

static inline uint64_t aneEnqueuePair(void *bind_ptr, const _Float16 *src_a, const _Float16 *src_b,
                                      _Float16 *dst_a, _Float16 *dst_b,
                                      void *ane_xa, void *ane_xb, void *ane_ya, void *ane_yb,
                                      int64_t xst, int64_t yst, int layer_i) {
    uint64_t seq = g_ane.enq_seq;
    AneJob *j = &g_ane.ring[seq & 15u];
    j->bind_ptr = bind_ptr;
    j->is_pair = 1;
    j->src = src_a; j->src_b = src_b;
    j->dst = dst_a; j->dst_b = dst_b;
    j->ane_x  = (_Float16 *)CAI.buf_addr(ane_xa);
    j->ane_xb = (_Float16 *)CAI.buf_addr(ane_xb);
    j->ane_y  = (const _Float16 *)CAI.buf_addr(ane_ya);
    j->ane_yb = (const _Float16 *)CAI.buf_addr(ane_yb);
    j->xst = xst;
    j->yst = yst;
    j->layer_i = layer_i;
    j->job_us = 0.0;
    uint64_t next = seq + 1;
    g_ane.enq_seq = next;
    atomic_store_explicit(&g_ane.prod_seq, next, memory_order_seq_cst);
    if (atomic_load_explicit(&g_ane.sleeping, memory_order_seq_cst)) {
        pthread_mutex_lock(&g_ane.mu);
        pthread_cond_signal(&g_ane.cv);
        pthread_mutex_unlock(&g_ane.mu);
    }
    return next;
}

static inline uint64_t aneEnqueuePair128(void *bind_ptr, const _Float16 *src128, _Float16 *dst128,
                                         void *ane_xa, void *ane_xb, void *ane_ya, void *ane_yb,
                                         int64_t xst, int64_t yst, int layer_i) {
    uint64_t seq = g_ane.enq_seq;
    AneJob *j = &g_ane.ring[seq & 15u];
    j->bind_ptr = bind_ptr;
    j->is_pair = 2;
    j->src = src128; j->src_b = NULL;
    j->dst = dst128; j->dst_b = NULL;
    j->ane_x  = (_Float16 *)CAI.buf_addr(ane_xa);
    j->ane_xb = (_Float16 *)CAI.buf_addr(ane_xb);
    j->ane_y  = (const _Float16 *)CAI.buf_addr(ane_ya);
    j->ane_yb = (const _Float16 *)CAI.buf_addr(ane_yb);
    j->xst = xst;
    j->yst = yst;
    j->layer_i = layer_i;
    j->job_us = 0.0;
    uint64_t next = seq + 1;
    g_ane.enq_seq = next;
    atomic_store_explicit(&g_ane.prod_seq, next, memory_order_seq_cst);
    if (atomic_load_explicit(&g_ane.sleeping, memory_order_seq_cst)) {
        pthread_mutex_lock(&g_ane.mu);
        pthread_cond_signal(&g_ane.cv);
        pthread_mutex_unlock(&g_ane.mu);
    }
    return next;
}

static inline uint64_t aneEnqueuePrepacked(void *bind_ptr, int layer_i) {
    uint64_t seq = g_ane.enq_seq;
    AneJob *j = &g_ane.ring[seq & 15u];
    j->bind_ptr = bind_ptr;
    j->is_pair = 3;
    j->src = NULL; j->src_b = NULL;
    j->dst = NULL; j->dst_b = NULL;
    j->ane_x = NULL; j->ane_xb = NULL;
    j->ane_y = NULL; j->ane_yb = NULL;
    j->xst = 0; j->yst = 0;
    j->layer_i = layer_i;
    j->job_us = 0.0;
    uint64_t next = seq + 1;
    g_ane.enq_seq = next;
    atomic_store_explicit(&g_ane.prod_seq, next, memory_order_seq_cst);
    if (atomic_load_explicit(&g_ane.sleeping, memory_order_seq_cst)) {
        pthread_mutex_lock(&g_ane.mu);
        pthread_cond_signal(&g_ane.cv);
        pthread_mutex_unlock(&g_ane.mu);
    }
    return next;
}

static inline void aneWaitSeq(uint64_t seq, double *busy_us, double *wait_us) {
    double tw0 = g_prof ? now_us() : 0.0;
    while (atomic_load_explicit(&g_ane.done_seq, memory_order_acquire) < seq) {}
    if (g_prof) {
        if (wait_us) *wait_us += (now_us() - tw0);
        if (busy_us) *busy_us += g_ane.ring[(seq - 1) & 15u].job_us;
    }
    if (g_ane.rc != 0) die("ANE pf L%d: %s", g_ane.ring[(seq - 1) & 15u].layer_i, g_ane.err);
}

static inline double cbGpuUs(id<MTLCommandBuffer> cb) {
    double s = cb.GPUStartTime, e = cb.GPUEndTime;
    return (e > s) ? (e - s) * 1e6 : 0.0;
}

// ---- Helper SHM Primitives -----------------------------------------------------------------------------------------
static inline uint64_t shmStartExchange(Tp2Shm *shm, uint64_t *seq, uint32_t bytes) {
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, HELPER_OP_RDMA_EXCH, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, bytes, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    return s;
}
static inline uint32_t shmWaitExchange(Tp2Shm *shm, uint64_t s) {
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (now_us() - t0 > 8e6) die("shmExchange timeout (8s) -- helper or peer died?");
    }
    return atomic_load_explicit(&shm->recv_slot, memory_order_relaxed);
}
static inline uint32_t shmExchange(Tp2Shm *shm, uint64_t *seq, uint32_t bytes) {
    return shmWaitExchange(shm, shmStartExchange(shm, seq, bytes));
}
static inline uint64_t shmStartExchange16(Tp2Shm *shm, uint64_t *seq, uint32_t bytes) {
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, HELPER_OP_RDMA_EXCH16, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, bytes, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    return s;
}
static inline uint32_t shmWaitExchange16(Tp2Shm *shm, uint64_t s) {
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (now_us() - t0 > 8e6) die("shmExchange16 timeout (8s) -- helper or peer died?");
    }
    return atomic_load_explicit(&shm->recv_slot, memory_order_relaxed);
}
static inline uint32_t shmExchange16(Tp2Shm *shm, uint64_t *seq, uint32_t bytes) {
    return shmWaitExchange16(shm, shmStartExchange16(shm, seq, bytes));
}
static inline uint64_t shmStartExchange32(Tp2Shm *shm, uint64_t *seq) {
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, HELPER_OP_RDMA_EXCH32, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, (uint32_t)SHM_T32_BYTES, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    return s;
}
static inline uint32_t shmWaitExchange32(Tp2Shm *shm, uint64_t s) {
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (now_us() - t0 > 8e6) die("shmExchange32 timeout (8s) -- helper or peer died?");
    }
    return atomic_load_explicit(&shm->recv_slot, memory_order_relaxed);
}
static inline uint32_t shmExchange32(Tp2Shm *shm, uint64_t *seq) {
    return shmWaitExchange32(shm, shmStartExchange32(shm, seq));
}
static inline uint64_t shmStartExchange32Q8(Tp2Shm *shm, uint64_t *seq) {
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, HELPER_OP_RDMA_EXCH32_Q8, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, t32QBytes(), memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    return s;
}
static inline uint32_t shmWaitExchange32Q8(Tp2Shm *shm, uint64_t s) {
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (now_us() - t0 > 8e6) die("shmExchange32Q8 timeout (8s) -- helper or peer died?");
    }
    return atomic_load_explicit(&shm->recv_slot, memory_order_relaxed);
}
static inline uint32_t shmExchange32Q8(Tp2Shm *shm, uint64_t *seq) {
    return shmWaitExchange32Q8(shm, shmStartExchange32Q8(shm, seq));
}
static inline uint64_t shmStartExchange64(Tp2Shm *shm, uint64_t *seq) {
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, HELPER_OP_RDMA_EXCH64, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, (uint32_t)SHM_PF_BYTES, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    return s;
}
static inline uint32_t shmWaitExchange64(Tp2Shm *shm, uint64_t s) {
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (now_us() - t0 > 10e6) die("shmExchange64 timeout (10s) -- helper or peer died?");
    }
    return atomic_load_explicit(&shm->recv_slot, memory_order_relaxed);
}
static inline uint32_t shmExchange64(Tp2Shm *shm, uint64_t *seq) {
    uint64_t s = shmStartExchange64(shm, seq);
    return shmWaitExchange64(shm, s);
}
static inline uint64_t shmStartExchange256BufBytes(Tp2Shm *shm, uint64_t *seq, uint32_t buf_idx, uint32_t nbytes) {
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, HELPER_OP_RDMA_EXCH256, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, (nbytes & ~1u) | (buf_idx & 1u), memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    return s;
}
static inline uint64_t shmStartExchange256Buf(Tp2Shm *shm, uint64_t *seq, uint32_t buf_idx) {
    return shmStartExchange256BufBytes(shm, seq, buf_idx, (uint32_t)SHM_PF256_BYTES);
}
static inline uint64_t shmStartExchange256(Tp2Shm *shm, uint64_t *seq) {
    return shmStartExchange256Buf(shm, seq, 0u);
}
static inline void shmWaitExchange256(Tp2Shm *shm, uint64_t s) {
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (now_us() - t0 > 10e6) die("shmExchange256 timeout (10s) -- helper or peer died?");
    }
}
static inline uint64_t shmExchange256(Tp2Shm *shm, uint64_t *seq) {
    uint64_t s = shmStartExchange256(shm, seq);
    shmWaitExchange256(shm, s);
    return s;
}
static inline void shmRelease(Tp2Shm *shm, uint64_t seq) {
    atomic_store_explicit(&shm->rel_seq, seq, memory_order_release);
}
static void shmSendBulk(Tp2Shm *shm, uint64_t *seq, const void *src, uint32_t bytes) {
    if (bytes > SHM_BULK_BYTES) die("shmSendBulk %u > SHM_BULK_BYTES", bytes);
    if (bytes > 0 && src && src != (const void *)shm->bulk_buf) memcpy(shm->bulk_buf, src, bytes);
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, HELPER_OP_TCP_SEND, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, bytes, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (now_us() - t0 > 10e6) die("shmSendBulk timeout (10s) -- helper or peer died?");
    }
}
static void shmRecvBulk(Tp2Shm *shm, uint64_t *seq, void *dst, uint32_t bytes, int allow_sleep) {
    if (bytes > SHM_BULK_BYTES) die("shmRecvBulk %u > SHM_BULK_BYTES", bytes);
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, allow_sleep ? HELPER_OP_TCP_RECV_IDLE : HELPER_OP_TCP_RECV, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, bytes, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (allow_sleep) {
            if (now_us() - t0 > 50000.0) {
                if (g_sig_stop) return;
                usleep(1000);
            }
        } else if (now_us() - t0 > 10e6) {
            die("shmRecvBulk timeout (10s) -- helper or peer died?");
        }
    }
    if (bytes > 0 && dst && dst != (void *)shm->bulk_buf) memcpy(dst, shm->bulk_buf, bytes);
}
static void shmQuit(Tp2Shm *shm, uint64_t *seq) {
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, HELPER_OP_QUIT, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s && now_us() - t0 < 2e6) usleep(1000);
}

// ---- Local State Copy Helpers (GDN & KV) ---------------------------------------------------------------------------
static void applyGdnRank(LayerGPU *L, const uint8_t *buf) {
    memcpy(L->CS.contents, buf, TP2_GDN_CS_BYTES);
    memcpy(L->S.contents, buf + TP2_GDN_CS_BYTES, TP2_GDN_S_BYTES);
}
static void extractGdnRank(LayerGPU *L, uint8_t *buf) {
    memcpy(buf, L->CS.contents, TP2_GDN_CS_BYTES);
    memcpy(buf + TP2_GDN_CS_BYTES, L->S.contents, TP2_GDN_S_BYTES);
}

static size_t kvChunkBytes(uint32_t nrows) {
    return (size_t)nrows * (512u + 4u + 512u + 4u); // K8 + KS + V8 + VS for 2 KV heads
}

static inline uint8_t f2e4m3_cpu(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t s = (u >> 24) & 0x80u;
    float a = fabsf(x); if (a > 448.0f) a = 448.0f;
    if (a < 0.015625f) return (uint8_t)(s | (uint32_t)rintf(a * 512.0f));
    uint32_t b; memcpy(&b, &a, 4);
    b += 0x7FFFFu + ((b >> 20) & 1u);
    uint32_t r = ((((b >> 23) - 120u) << 3) | ((b >> 20) & 7u));
    return (uint8_t)(s | (r < 0x7Eu ? r : 0x7Eu));
}

static void applyKvRank(LayerGPU *L, uint32_t Lmax, uint32_t p0, uint32_t nrows, const uint8_t *buf) {
    size_t k8_b = (size_t)2 * 256 * nrows;
    size_t ks_b = (size_t)2 * nrows * 2;
    size_t v8_b = (size_t)2 * nrows * 256;
    const int8_t *sk8 = (const int8_t *)buf;
    const uint16_t *sks = (const uint16_t *)(buf + k8_b);
    const int8_t *sv8 = (const int8_t *)(buf + k8_b + ks_b);
    const uint16_t *svs = (const uint16_t *)(buf + k8_b + ks_b + v8_b);

    int8_t *dk8 = (int8_t *)L->K8.contents;
    uint16_t *dks = (uint16_t *)L->KS.contents;
    int8_t *dv8 = (int8_t *)L->V8.contents;
    uint16_t *dvs = (uint16_t *)L->VS.contents;
    uint8_t *dvf = (uint8_t *)L->Vf.contents;

    for (uint32_t kh = 0; kh < 2; kh++) {
        for (uint32_t d = 0; d < 256; d++) {
            memcpy(dk8 + ((size_t)kh * 256 + d) * Lmax + p0,
                   sk8 + ((size_t)kh * 256 + d) * nrows, nrows);
        }
        memcpy(dks + (size_t)kh * Lmax + p0, sks + (size_t)kh * nrows, (size_t)nrows * 2);
        memcpy(dv8 + ((size_t)kh * Lmax + p0) * 256, sv8 + (size_t)kh * nrows * 256, (size_t)nrows * 256);
        memcpy(dvs + (size_t)kh * Lmax + p0, svs + (size_t)kh * nrows, (size_t)nrows * 2);
        const _Float16 *vsp = (const _Float16 *)(svs + (size_t)kh * nrows);
        const int8_t *v8p = sv8 + (size_t)kh * nrows * 256;
        for (uint32_t r = 0; r < nrows; r++) {
            float sc = (float)vsp[r];
            for (uint32_t d = 0; d < 256; d++) {
                float fv = (float)v8p[(size_t)r * 256 + d] * sc;
                size_t idx = (((size_t)kh * 4 + (d >> 6)) * Lmax + (p0 + r)) * 64 + (d & 63u);
                dvf[idx] = f2e4m3_cpu((float)(_Float16)fv);
            }
        }
    }
}

static void extractKvRank(LayerGPU *L, uint32_t Lmax, uint32_t p0, uint32_t nrows, uint8_t *buf) {
    size_t k8_b = (size_t)2 * 256 * nrows;
    size_t ks_b = (size_t)2 * nrows * 2;
    size_t v8_b = (size_t)2 * nrows * 256;
    int8_t *dk8 = (int8_t *)buf;
    uint16_t *dks = (uint16_t *)(buf + k8_b);
    int8_t *dv8 = (int8_t *)(buf + k8_b + ks_b);
    uint16_t *dvs = (uint16_t *)(buf + k8_b + ks_b + v8_b);

    const int8_t *sk8 = (const int8_t *)L->K8.contents;
    const uint16_t *sks = (const uint16_t *)L->KS.contents;
    const int8_t *sv8 = (const int8_t *)L->V8.contents;
    const uint16_t *svs = (const uint16_t *)L->VS.contents;

    for (uint32_t kh = 0; kh < 2; kh++) {
        for (uint32_t d = 0; d < 256; d++) {
            memcpy(dk8 + ((size_t)kh * 256 + d) * nrows,
                   sk8 + ((size_t)kh * 256 + d) * Lmax + p0, nrows);
        }
        memcpy(dks + (size_t)kh * nrows, sks + (size_t)kh * Lmax + p0, (size_t)nrows * 2);
        memcpy(dv8 + (size_t)kh * nrows * 256, sv8 + ((size_t)kh * Lmax + p0) * 256, (size_t)nrows * 256);
        memcpy(dvs + (size_t)kh * nrows, svs + (size_t)kh * Lmax + p0, (size_t)nrows * 2);
    }
}

static void runPreDraftKvOnlyCh(PipeT *Pd, Tp2Shm *shm, uint64_t *seq, id<MTLBuffer> mix_send, int T,
                                const uint16_t *taps0, const uint16_t *taps1, int slot0, int slot1, int ch_base);
static void runHeadWithPreDraftKvCh(PipeT *Pd, Tp2Shm *shm, uint64_t *seq, id<MTLBuffer> mix_send, int T, void *h_bind,
                                    const uint16_t *taps0, const uint16_t *taps1, int slot0, int slot1, int ch_base);
static void runHeadWithPreDraftKv(PipeT *Pd, Tp2Shm *shm, uint64_t *seq, id<MTLBuffer> mix_send, int T, void *h_bind,
                                  const uint16_t *taps0, const uint16_t *taps1, int slot0, int slot1);

static _Float16 *g_hy_snap = NULL;
static void snapshotHy16(const _Float16 *hy, int64_t hy_st, int n_rows) {
    if (!g_hy_snap) {
        if (posix_memalign((void **)&g_hy_snap, 64, (size_t)16 * TP2_V_HALF * sizeof(_Float16)) != 0) die("oom g_hy_snap");
    }
    _Float16 *dst = g_hy_snap;
    dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)n_rows, par_q, ^(size_t t) {
        memcpy(dst + t * (size_t)TP2_V_HALF, hy + t * (size_t)hy_st, (size_t)TP2_V_HALF * sizeof(_Float16));
    });
}

static void processVerifyHalfHead(const _Float16 *src_hy, int64_t src_st, int rank, Tp2Shm *shm, uint64_t *seq,
                                  int use_exch16, uint32_t msg16, int do_topk, uint32_t topk_req, int half, int n_tok,
                                  BestTok best[32], uint32_t *out_tk_ids, float *out_tk_vals) {
    if (do_topk) {
        BestTok *loc_tk = (BestTok *)shm->send_buf;
        localHeadTopKBuf(src_hy, src_st, rank, n_tok, (int)topk_req, loc_tk);
        const BestTok *peer_tk;
        size_t bytes_now = (size_t)n_tok * (size_t)topk_req * sizeof(BestTok);
        if (use_exch16 && bytes_now > 81920u) {
            uint32_t sph = shmExchange16(shm, seq, msg16);
            memcpy(shm->recv16_buf, shm->recv_buf[sph & 0xffu], 81920u);
            memcpy(shm->recv16_buf + 81920u, shm->recv_buf[(sph >> 8) & 0xffu], 81920u);
            peer_tk = (const BestTok *)shm->recv16_buf;
        } else {
            uint32_t slh = shmExchange(shm, seq, use_exch16 ? 81920u : msg16);
            peer_tk = (const BestTok *)shm->recv_buf[slh];
        }
        if (rank == 0 && out_tk_ids) {
            for (int t = 0; t < n_tok; t++) {
                int tg = half * 16 + t;
                mergeTopKRow(loc_tk + (size_t)t * topk_req, peer_tk + (size_t)t * topk_req,
                             (int)topk_req, out_tk_ids + (size_t)tg * topk_req, out_tk_vals + (size_t)tg * topk_req,
                             &best[tg]);
            }
        } else {
            for (int t = 0; t < n_tok; t++) {
                BestTok a = loc_tk[(size_t)t * topk_req], b = peer_tk[(size_t)t * topk_req];
                best[half * 16 + t] = (b.val > a.val || (b.val == a.val && b.tok < a.tok)) ? b : a;
            }
        }
        shmRelease(shm, *seq);
    } else {
        BestTok *bp = best + half * 16;
        localHeadArgmaxBuf(src_hy, src_st, rank, n_tok, bp);
        memcpy(shm->send_buf, bp, (size_t)n_tok * sizeof(BestTok));
        uint32_t slh = shmExchange(shm, seq, use_exch16 ? 81920u : msg16);
        const BestTok *peer_b = (const BestTok *)shm->recv_buf[slh];
        for (int t = 0; t < n_tok; t++) if (peer_b[t].val > bp[t].val) bp[t] = peer_b[t];
        shmRelease(shm, *seq);
    }
}

// ---- Core 64-Layer Verify Step (shared by Rank 0 and Rank 1; supports dynamic T=8 / T=16!) -------------------------
static void runVerify64(id<MTLCommandQueue> q, PipeT *P, PipeT *P_all, PipeT *P8, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                        id<MTLBuffer> xbuf, id<MTLBuffer> mix_send, Tp2CtrlShm *ctrl,
                        const Tp2Req *req, Tp2Resp *resp, int T_run) {
    kaTouch();
    if (g_gd.ready) {
        waitPreKvCPU(P8 ? P8 : P_all);
        g_gd.pre_kv_valid = 0;
        for (int k = 0; k < 4; k++) g_gd.pre_kv_slot[k] = -1;
    }
    int T = T_run;
    R->last_T = T;
    if (g_active_slot >= 0 && g_active_slot < g_num_slots) g_slots[g_active_slot].last_T = T;
    g_gd.last_T = T;
    int use_t8_ane = (T == 8 && R->has_dyn_t8);
    int use_exch16 = (T == 16 && R->has_dyn_t8);
    uint32_t msgBytes = (uint32_t)(TP2_HID * T * 2);
    uint32_t dummy_cp[16] = {0};
    TreeGDNPrm tp; AttnPrm ap;
    buildTreePrm(&tp, &ap, req->parent, dummy_cp, 1, T);
    fillRoPEForDepths((float *)P->cs.contents, req->p0, req->depth, T);

    void **ane_x_arr    = use_t8_ane ? R->ane_x8    : R->ane_x;
    void **ane_y_arr    = use_t8_ane ? R->ane_y8    : R->ane_y;
    void **ane_bind_arr = use_t8_ane ? R->ane_bind8 : R->ane_bind;
    int64_t *ane_xst_a  = use_t8_ane ? R->ane_xst8  : R->ane_xst;
    int64_t *ane_yst_a  = use_t8_ane ? R->ane_yst8  : R->ane_yst;

    void *hx_buf   = use_t8_ane ? R->head_x8    : R->head_x;
    void *hy_buf   = use_t8_ane ? R->head_y8    : R->head_y;
    void *h_bind   = use_t8_ane ? R->head_bind8 : R->head_bind;
    int64_t hx_st  = use_t8_ane ? R->head_xst8  : R->head_xst;
    int64_t hy_st  = use_t8_ane ? R->head_yst8  : R->head_yst;
    const _Float16 *hy_f16 = (const _Float16 *)CAI.buf_addr(hy_buf);

    char err[2048] = {0};
    double t0 = now_us();
    double pf_gmix = 0, pf_gffn = 0, pf_ane = 0, pf_rdma = 0, pf_cpu = 0;
    int next_tap = 0;
    float *dec_inv_p = (float *)P->dec_inv.contents;
    computeRmsInvDec((const _Float16 *)xbuf.contents, dec_inv_p, T);

    int use_spin = (g_spin_ev && P->spin_ev != nil);
    int use_precommit = (g_precommit && use_spin && P->cpu_ev != nil);
    int pure_gpu = R->pure_gpu_ffn;
    int use_m4 = 0;
    if (@available(macOS 26.0, *)) {
        use_m4 = (g_m4.ready && use_spin && !use_precommit);
    }
    int do_cm = 0;
    PipeT *P_cm_use = NULL;
    uint32_t cm_p0_use = 0;
    TreeGDNPrm cm_tp_use;
    memset(&cm_tp_use, 0, sizeof cm_tp_use);
    if (g_pend_cm4.valid) flushPendingCommit4(P8, R);
    if (g_pend_cm.valid) {
        if (use_m4) {
            do_cm = 1;
            P_cm_use = (g_pend_cm.T_cm == 8 && P8) ? P8 : P_all;
            cm_p0_use = g_pend_cm.p0;
            cm_tp_use = g_pend_cm.tp;
            g_pend_cm.valid = 0;
            g_pend_cm4.valid = 0;
        } else {
            flushPendingCommit(q, P_all, P8, R);
        }
    }

    // Pre-encode layer 0 mixer CB before loop (Metal 3 only; Metal 4 uses static alloc[0..1]!)
    id<MTLCommandBuffer> cb_mix = nil;
    if (!use_m4) {
        waitM4PendingCommitCPU();
        @autoreleasepool {
            cb_mix = [q commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e0 = [cb_mix computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encodeHalfMixer(e0, P, &R->L[0], R->Lmax, xbuf, mix_send, req->p0, &tp, &ap);
            [e0 endEncoding];
        }
    }

    atomic_store_explicit(&g_gpu_busy, 1, memory_order_release);
    if (use_m4) {
        if (@available(macOS 26.0, *)) {
            // Metal 4 Mode A3: 2 alternating MTL4CommandAllocators + static MTLResidencySet (0 ObjC allocs, 0 residency walk!)
            [g_m4.alloc[0] reset];
            [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
            {
                id<MTL4ComputeCommandEncoder> e0 = [g_m4.cb[0] computeCommandEncoder];
                [e0 setArgumentTable:g_m4.at[0]];
                M4Enc m0 = {e0, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
                encodeHalfMixerM4(&m0, P, &R->L[0], R->Lmax, xbuf, mix_send, req->p0, &tp, &ap,
                                  do_cm, P_cm_use, cm_p0_use, &cm_tp_use);
                [e0 endEncoding];
            }
            [g_m4.cb[0] endCommandBuffer];

            // GPU-side synchronization with any async commitRank64 launched during runDraftStep's head_T8 (0 CPU stall!)
            if (g_m4.cm_need_gpu_wait && g_m4.cm_ev_val > 0 && g_m4.cm_ev_obj != nil) {
                [g_m4.q4 waitForEvent:g_m4.cm_ev_obj value:g_m4.cm_ev_val];
                g_m4.cm_need_gpu_wait = 0;
            }

            // Commit L0 mixer immediately; subsequent layers commit right after add3InPlaceInv (hiding shmRelease + tap captures!)
            uint64_t ev_m = ++P->spin_val;
            id<MTL4CommandBuffer> cbm0 = g_m4.cb[0];
            [g_m4.q4 commit:&cbm0 count:1];
            [g_m4.q4 signalEvent:P->spin_ev value:ev_m];

            for (int i = 0; i < R->n_layers; i++) {
                double tg0 = g_prof ? now_us() : 0.0;

                // Encode FFN for layer i into slot 1 while GPU executes mixer in slot 0!
                [g_m4.alloc[1] reset];
                [g_m4.cb[1] beginCommandBufferWithAllocator:g_m4.alloc[1]];
                {
                    id<MTL4ComputeCommandEncoder> ef = [g_m4.cb[1] computeCommandEncoder];
                    [ef setArgumentTable:g_m4.at[1]];
                    M4Enc mf = {ef, g_m4.at[1], (uint8_t *)g_m4.cbuf[1].contents, g_m4.cbuf[1].gpuAddress, 0u};
                    encodeGpuFFNSliceM4(&mf, P, &R->L[i], xbuf, pure_gpu ? mix_send : P->ffn_y16);
                    [ef endEncoding];
                }
                [g_m4.cb[1] endCommandBuffer];

                while (P->spin_ev.signaledValue < ev_m) {}
                if (g_prof) pf_gmix += (now_us() - tg0);

                double tr0 = g_prof ? now_us() : 0.0;
                uint64_t s1 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);
                uint64_t ev_f = ++P->spin_val;
                id<MTL4CommandBuffer> cbf4 = g_m4.cb[1];
                if (use_exch16) {
                    uint32_t sp1 = shmWaitExchange16(shm, s1);
                    double tc0 = g_prof ? now_us() : 0.0;
                    if (g_prof) pf_rdma += (tc0 - tr0);
                    const _Float16 *r1_lo = (const _Float16 *)shm->recv_buf[sp1 & 0xffu];
                    const _Float16 *r1_hi = (const _Float16 *)shm->recv_buf[(sp1 >> 8) & 0xffu];
                    if (pure_gpu) {
                        add3InPlaceInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r1_lo, r1_hi, dec_inv_p);
                    } else {
                        add3AndPackANEInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                                                 r1_lo, r1_hi, (_Float16 *)CAI.buf_addr(ane_x_arr[i]), ane_xst_a[i], dec_inv_p);
                    }
                    if (g_prof) pf_cpu += (now_us() - tc0);
                    [g_m4.q4 commit:&cbf4 count:1];
                    [g_m4.q4 signalEvent:P->spin_ev value:ev_f];
                    shmRelease(shm, s1);
                } else {
                    uint32_t sl1 = shmWaitExchange(shm, s1);
                    double tc0 = g_prof ? now_us() : 0.0;
                    if (g_prof) pf_rdma += (tc0 - tr0);
                    const _Float16 *r1_p = (const _Float16 *)shm->recv_buf[sl1];
                    if (pure_gpu) {
                        add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r1_p, dec_inv_p, T);
                    } else {
                        add3AndPackANEInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                                          r1_p, (_Float16 *)CAI.buf_addr(ane_x_arr[i]), ane_xst_a[i], dec_inv_p, T);
                    }
                    if (g_prof) pf_cpu += (now_us() - tc0);
                    [g_m4.q4 commit:&cbf4 count:1];
                    [g_m4.q4 signalEvent:P->spin_ev value:ev_f];
                    shmRelease(shm, s1);
                }

                double tf0 = g_prof ? now_us() : 0.0;
                uint64_t ane_seq = 0;
                if (!pure_gpu) {
                    if (g_ane_started) {
                        ane_seq = aneEnqueuePrepacked(ane_bind_arr[i], i);
                    } else {
                        double ta0 = g_prof ? now_us() : 0.0;
                        if (CAI.run(1, &ane_bind_arr[i], NULL, err, sizeof err) != 0) die("ANE L%d: %s", i, err);
                        if (g_prof) pf_ane += (now_us() - ta0);
                    }
                }
                if (i + 1 < R->n_layers) {
                    // Encode mixer for layer i+1 into slot 0 while GPU (+ ANE!) execute FFN in parallel!
                    [g_m4.alloc[0] reset];
                    [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
                    {
                        id<MTL4ComputeCommandEncoder> en = [g_m4.cb[0] computeCommandEncoder];
                        [en setArgumentTable:g_m4.at[0]];
                        M4Enc mn = {en, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
                        encodeHalfMixerM4(&mn, P, &R->L[i + 1], R->Lmax, xbuf, mix_send, req->p0, &tp, &ap,
                                          do_cm, P_cm_use, cm_p0_use, &cm_tp_use);
                        [en endEncoding];
                    }
                    [g_m4.cb[0] endCommandBuffer];
                }
                while (P->spin_ev.signaledValue < ev_f) {}
                if (g_prof) pf_gffn += (now_us() - tf0);
                if (ane_seq > 0) {
                    aneWaitSeq(ane_seq, g_prof ? &pf_ane : NULL, NULL);
                }

                if (!pure_gpu) {
                    double tc1 = g_prof ? now_us() : 0.0;
                    sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(ane_y_arr[i]), ane_yst_a[i],
                                    (const _Float16 *)P->ffn_y16.contents, (_Float16 *)shm->send_buf, T);
                    if (g_prof) pf_cpu += (now_us() - tc1);
                }
                double tr1 = g_prof ? now_us() : 0.0;
                uint64_t s2 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);
                if (use_exch16) {
                    uint32_t sp2 = shmWaitExchange16(shm, s2);
                    double tc2 = g_prof ? now_us() : 0.0;
                    if (g_prof) pf_rdma += (tc2 - tr1);
                    const _Float16 *r2_lo = (const _Float16 *)shm->recv_buf[sp2 & 0xffu];
                    const _Float16 *r2_hi = (const _Float16 *)shm->recv_buf[(sp2 >> 8) & 0xffu];
                    if (i + 1 < R->n_layers) {
                        add3InPlaceInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r2_lo, r2_hi, dec_inv_p);
                        if (g_prof) pf_cpu += (now_us() - tc2);
                        ev_m = ++P->spin_val;
                        id<MTL4CommandBuffer> cbm = g_m4.cb[0];
                        [g_m4.q4 commit:&cbm count:1];
                        [g_m4.q4 signalEvent:P->spin_ev value:ev_m];
                    } else {
                        add3AndPackANESplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r2_lo, r2_hi,
                                              (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
                        if (g_prof) pf_cpu += (now_us() - tc2);
                    }
                    shmRelease(shm, s2);
                } else {
                    uint32_t sl2 = shmWaitExchange(shm, s2);
                    double tc2 = g_prof ? now_us() : 0.0;
                    if (g_prof) pf_rdma += (tc2 - tr1);
                    const _Float16 *r_ptr2 = (const _Float16 *)shm->recv_buf[sl2];
                    if (i + 1 < R->n_layers) {
                        add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2, dec_inv_p, T);
                        if (g_prof) pf_cpu += (now_us() - tc2);
                        ev_m = ++P->spin_val;
                        id<MTL4CommandBuffer> cbm = g_m4.cb[0];
                        [g_m4.q4 commit:&cbm count:1];
                        [g_m4.q4 signalEvent:P->spin_ev value:ev_m];
                    } else {
                        add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2,
                                       (_Float16 *)CAI.buf_addr(hx_buf), hx_st, T);
                        if (g_prof) pf_cpu += (now_us() - tc2);
                    }
                    shmRelease(shm, s2);
                }
                if (next_tap < TP2_NTAPS && i == TAP_LAYERS[next_tap]) {
                    if (ctrl) captureTap((const uint16_t *)xbuf.contents, ctrl->taps, next_tap, T);
                    if (g_gd.ready) captureTapRank((const uint16_t *)xbuf.contents, next_tap, T);
                    next_tap++;
                }
            }
        }
    } else if (use_precommit) {
        // Mode B: 1-ahead pre-commit! Encode & commit next CB while GPU runs current CB; release via cpu_ev after RDMA!
        // Eliminates 128 x [cb commit] IOKit submission latency from the critical path (-7..-13 ms/verify!).
        uint64_t ev_m = ++P->spin_val;
        [cb_mix encodeSignalEvent:P->spin_ev value:ev_m];
        [cb_mix commit];

        for (int i = 0; i < R->n_layers; i++) {
            double tg0 = g_prof ? now_us() : 0.0;
            uint64_t cv_f = ++P->cpu_val;
            uint64_t ev_f = ++P->spin_val;
            id<MTLCommandBuffer> cbf = nil;
            @autoreleasepool {
                cbf = [q commandBufferWithUnretainedReferences];
                [cbf encodeWaitForEvent:P->cpu_ev value:cv_f];
                id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(ef, P, &R->L[i], xbuf, pure_gpu ? mix_send : P->ffn_y16);
                [ef endEncoding];
                [cbf encodeSignalEvent:P->spin_ev value:ev_f];
                [cbf commit];
            }
            while (P->spin_ev.signaledValue < ev_m) {}
            if (g_prof) pf_gmix += (now_us() - tg0);
            cb_mix = nil;

            double tr0 = g_prof ? now_us() : 0.0;
            uint64_t s1 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);
            if (use_exch16) {
                uint32_t sp1 = shmWaitExchange16(shm, s1);
                double tc0 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc0 - tr0);
                const _Float16 *r1_lo = (const _Float16 *)shm->recv_buf[sp1 & 0xffu];
                const _Float16 *r1_hi = (const _Float16 *)shm->recv_buf[(sp1 >> 8) & 0xffu];
                if (pure_gpu) {
                    add3InPlaceInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r1_lo, r1_hi, dec_inv_p);
                } else {
                    add3AndPackANEInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                                             r1_lo, r1_hi, (_Float16 *)CAI.buf_addr(ane_x_arr[i]), ane_xst_a[i], dec_inv_p);
                }
                shmRelease(shm, s1);
                if (g_prof) pf_cpu += (now_us() - tc0);
            } else {
                uint32_t sl1 = shmWaitExchange(shm, s1);
                double tc0 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc0 - tr0);
                const _Float16 *r1_p = (const _Float16 *)shm->recv_buf[sl1];
                if (pure_gpu) {
                    add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r1_p, dec_inv_p, T);
                } else {
                    add3AndPackANEInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                                      r1_p, (_Float16 *)CAI.buf_addr(ane_x_arr[i]), ane_xst_a[i], dec_inv_p, T);
                }
                shmRelease(shm, s1);
                if (g_prof) pf_cpu += (now_us() - tc0);
            }

            // Release pre-committed FFN CB on GPU immediately!
            P->cpu_ev.signaledValue = cv_f;
            double tf0 = g_prof ? now_us() : 0.0;
            if (!pure_gpu) {
                double ta0 = g_prof ? now_us() : 0.0;
                if (CAI.run(1, &ane_bind_arr[i], NULL, err, sizeof err) != 0) die("ANE L%d: %s", i, err);
                if (g_prof) pf_ane += (now_us() - ta0);
            }

            uint64_t cv_m_next = 0, ev_m_next = 0;
            if (i + 1 < R->n_layers) {
                cv_m_next = ++P->cpu_val;
                ev_m_next = ++P->spin_val;
                @autoreleasepool {
                    cb_mix = [q commandBufferWithUnretainedReferences];
                    [cb_mix encodeWaitForEvent:P->cpu_ev value:cv_m_next];
                    id<MTLComputeCommandEncoder> en = [cb_mix computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encodeHalfMixer(en, P, &R->L[i + 1], R->Lmax, xbuf, mix_send, req->p0, &tp, &ap);
                    [en endEncoding];
                    [cb_mix encodeSignalEvent:P->spin_ev value:ev_m_next];
                    [cb_mix commit];
                }
            }
            while (P->spin_ev.signaledValue < ev_f) {}
            if (g_prof) pf_gffn += (now_us() - tf0);
            cbf = nil;

            if (!pure_gpu) {
                double tc1 = g_prof ? now_us() : 0.0;
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(ane_y_arr[i]), ane_yst_a[i],
                                (const _Float16 *)P->ffn_y16.contents, (_Float16 *)shm->send_buf, T);
                if (g_prof) pf_cpu += (now_us() - tc1);
            }
            double tr1 = g_prof ? now_us() : 0.0;
            uint64_t s2 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);
            if (use_exch16) {
                uint32_t sp2 = shmWaitExchange16(shm, s2);
                double tc2 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc2 - tr1);
                const _Float16 *r2_lo = (const _Float16 *)shm->recv_buf[sp2 & 0xffu];
                const _Float16 *r2_hi = (const _Float16 *)shm->recv_buf[(sp2 >> 8) & 0xffu];
                if (i + 1 < R->n_layers) {
                    add3InPlaceInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r2_lo, r2_hi, dec_inv_p);
                } else {
                    add3AndPackANESplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r2_lo, r2_hi,
                                          (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
                }
                shmRelease(shm, s2);
                if (g_prof) pf_cpu += (now_us() - tc2);
            } else {
                uint32_t sl2 = shmWaitExchange(shm, s2);
                double tc2 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc2 - tr1);
                const _Float16 *r_ptr2 = (const _Float16 *)shm->recv_buf[sl2];
                if (i + 1 < R->n_layers) {
                    add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2, dec_inv_p, T);
                } else {
                    add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2,
                                   (_Float16 *)CAI.buf_addr(hx_buf), hx_st, T);
                }
                shmRelease(shm, s2);
                if (g_prof) pf_cpu += (now_us() - tc2);
            }

            if (i + 1 < R->n_layers) {
                P->cpu_ev.signaledValue = cv_m_next;
                ev_m = ev_m_next;
            }
            if (next_tap < TP2_NTAPS && i == TAP_LAYERS[next_tap]) {
                if (ctrl) captureTap((const uint16_t *)xbuf.contents, ctrl->taps, next_tap, T);
                if (g_gd.ready) captureTapRank((const uint16_t *)xbuf.contents, next_tap, T);
                next_tap++;
            }
        }
    } else if (use_spin) {
        // Mode A3: Encode + encodeSignalEvent + enqueue NEXT CB behind active GPU execution!
        // Only a single [cb commit] runs on the critical path after RDMA + add3 (-3 ms at T=8 with light kaThread!).
        uint64_t ev_m = ++P->spin_val;
        [cb_mix encodeSignalEvent:P->spin_ev value:ev_m];
        [cb_mix enqueue];

        for (int i = 0; i < R->n_layers; i++) {
            [cb_mix commit];
            double tg0 = g_prof ? now_us() : 0.0;

            uint64_t ev_f = ++P->spin_val;
            id<MTLCommandBuffer> cbf = nil;
            @autoreleasepool {
                cbf = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(ef, P, &R->L[i], xbuf, pure_gpu ? mix_send : P->ffn_y16);
                [ef endEncoding];
                [cbf encodeSignalEvent:P->spin_ev value:ev_f];
                [cbf enqueue];
            }
            while (P->spin_ev.signaledValue < ev_m) {}
            if (g_prof) pf_gmix += (now_us() - tg0);
            cb_mix = nil;

            double tr0 = g_prof ? now_us() : 0.0;
            uint64_t s1 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);
            if (use_exch16) {
                uint32_t sp1 = shmWaitExchange16(shm, s1);
                double tc0 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc0 - tr0);
                const _Float16 *r1_lo = (const _Float16 *)shm->recv_buf[sp1 & 0xffu];
                const _Float16 *r1_hi = (const _Float16 *)shm->recv_buf[(sp1 >> 8) & 0xffu];
                if (pure_gpu) {
                    add3InPlaceInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r1_lo, r1_hi, dec_inv_p);
                } else {
                    add3AndPackANEInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                                             r1_lo, r1_hi, (_Float16 *)CAI.buf_addr(ane_x_arr[i]), ane_xst_a[i], dec_inv_p);
                }
                if (g_prof) pf_cpu += (now_us() - tc0);
                [cbf commit];
                shmRelease(shm, s1);
            } else {
                uint32_t sl1 = shmWaitExchange(shm, s1);
                double tc0 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc0 - tr0);
                const _Float16 *r1_p = (const _Float16 *)shm->recv_buf[sl1];
                if (pure_gpu) {
                    add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r1_p, dec_inv_p, T);
                } else {
                    add3AndPackANEInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                                      r1_p, (_Float16 *)CAI.buf_addr(ane_x_arr[i]), ane_xst_a[i], dec_inv_p, T);
                }
                if (g_prof) pf_cpu += (now_us() - tc0);
                [cbf commit];
                shmRelease(shm, s1);
            }

            double tf0 = g_prof ? now_us() : 0.0;
            if (!pure_gpu) {
                double ta0 = g_prof ? now_us() : 0.0;
                if (CAI.run(1, &ane_bind_arr[i], NULL, err, sizeof err) != 0) die("ANE L%d: %s", i, err);
                if (g_prof) pf_ane += (now_us() - ta0);
            }
            uint64_t ev_m_next = 0;
            if (i + 1 < R->n_layers) {
                ev_m_next = ++P->spin_val;
                @autoreleasepool {
                    cb_mix = [q commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> en = [cb_mix computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encodeHalfMixer(en, P, &R->L[i + 1], R->Lmax, xbuf, mix_send, req->p0, &tp, &ap);
                    [en endEncoding];
                    [cb_mix encodeSignalEvent:P->spin_ev value:ev_m_next];
                    [cb_mix enqueue];
                }
            }
            while (P->spin_ev.signaledValue < ev_f) {}
            if (g_prof) pf_gffn += (now_us() - tf0);
            cbf = nil;
            ev_m = ev_m_next;

            if (!pure_gpu) {
                double tc1 = g_prof ? now_us() : 0.0;
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(ane_y_arr[i]), ane_yst_a[i],
                                (const _Float16 *)P->ffn_y16.contents, (_Float16 *)shm->send_buf, T);
                if (g_prof) pf_cpu += (now_us() - tc1);
            }
            double tr1 = g_prof ? now_us() : 0.0;
            uint64_t s2 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);
            if (use_exch16) {
                uint32_t sp2 = shmWaitExchange16(shm, s2);
                double tc2 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc2 - tr1);
                const _Float16 *r2_lo = (const _Float16 *)shm->recv_buf[sp2 & 0xffu];
                const _Float16 *r2_hi = (const _Float16 *)shm->recv_buf[(sp2 >> 8) & 0xffu];
                if (i + 1 < R->n_layers) {
                    add3InPlaceInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r2_lo, r2_hi, dec_inv_p);
                } else {
                    add3AndPackANESplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r2_lo, r2_hi,
                                          (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
                }
                shmRelease(shm, s2);
                if (g_prof) pf_cpu += (now_us() - tc2);
            } else {
                uint32_t sl2 = shmWaitExchange(shm, s2);
                double tc2 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc2 - tr1);
                const _Float16 *r_ptr2 = (const _Float16 *)shm->recv_buf[sl2];
                if (i + 1 < R->n_layers) {
                    add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2, dec_inv_p, T);
                } else {
                    add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2,
                                   (_Float16 *)CAI.buf_addr(hx_buf), hx_st, T);
                }
                shmRelease(shm, s2);
                if (g_prof) pf_cpu += (now_us() - tc2);
            }
            if (next_tap < TP2_NTAPS && i == TAP_LAYERS[next_tap]) {
                if (ctrl) captureTap((const uint16_t *)xbuf.contents, ctrl->taps, next_tap, T);
                if (g_gd.ready) captureTapRank((const uint16_t *)xbuf.contents, next_tap, T);
                next_tap++;
            }
        }
    } else for (int i = 0; i < R->n_layers; i++) {
        if (use_spin) {
            uint64_t ev_m = ++P->spin_val;
            [cb_mix encodeSignalEvent:P->spin_ev value:ev_m];
            [cb_mix commit];
            double tg0 = g_prof ? now_us() : 0.0;
            while (P->spin_ev.signaledValue < ev_m) {}
            if (g_prof) pf_gmix += (now_us() - tg0);
        } else {
            [cb_mix commit];
            [cb_mix waitUntilCompleted];
            if (g_prof) pf_gmix += cbGpuUs(cb_mix);
        }
        cb_mix = nil;

        double tr0 = g_prof ? now_us() : 0.0;
        uint64_t s1 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);

        // Hide GPU FFN Metal command buffer encoding completely behind RDMA #1!
        // In pure_gpu_ffn mode (8K R0 / 9K R1), write FFN directly into mix_send (shm->send_buf) -> zero CPU copy!
        id<MTLCommandBuffer> cbf = nil;
        @autoreleasepool {
            cbf = [q commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encodeGpuFFNSlice(ef, P, &R->L[i], xbuf, pure_gpu ? mix_send : P->ffn_y16);
            [ef endEncoding];
        }

        if (use_exch16) {
            uint32_t sp1 = shmWaitExchange16(shm, s1);
            double tc0 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_rdma += (tc0 - tr0);
            const _Float16 *r1_lo = (const _Float16 *)shm->recv_buf[sp1 & 0xffu];
            const _Float16 *r1_hi = (const _Float16 *)shm->recv_buf[(sp1 >> 8) & 0xffu];
            if (pure_gpu) {
                add3InPlaceInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r1_lo, r1_hi, dec_inv_p);
            } else {
                add3AndPackANEInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                                         r1_lo, r1_hi, (_Float16 *)CAI.buf_addr(ane_x_arr[i]), ane_xst_a[i], dec_inv_p);
            }
            shmRelease(shm, s1);
            if (g_prof) pf_cpu += (now_us() - tc0);
        } else {
            uint32_t sl1 = shmWaitExchange(shm, s1);
            double tc0 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_rdma += (tc0 - tr0);
            const _Float16 *r1_p = (const _Float16 *)shm->recv_buf[sl1];
            if (pure_gpu) {
                add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r1_p, dec_inv_p, T);
            } else {
                add3AndPackANEInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                                  r1_p, (_Float16 *)CAI.buf_addr(ane_x_arr[i]), ane_xst_a[i], dec_inv_p, T);
            }
            shmRelease(shm, s1);
            if (g_prof) pf_cpu += (now_us() - tc0);
        }

        uint64_t ev_f = 0;
        if (use_spin) {
            ev_f = ++P->spin_val;
            [cbf encodeSignalEvent:P->spin_ev value:ev_f];
        }
        [cbf commit];
        if (!pure_gpu) {
            double ta0 = g_prof ? now_us() : 0.0;
            if (CAI.run(1, &ane_bind_arr[i], NULL, err, sizeof err) != 0) die("ANE L%d: %s", i, err);
            if (g_prof) pf_ane += (now_us() - ta0);
        }
        if (use_spin) {
            double tf0 = g_prof ? now_us() : 0.0;
            while (P->spin_ev.signaledValue < ev_f) {}
            if (g_prof) pf_gffn += (now_us() - tf0);
        } else {
            [cbf waitUntilCompleted];
            if (g_prof) pf_gffn += cbGpuUs(cbf);
        }
        cbf = nil;

        if (!pure_gpu) {
            double tc1 = g_prof ? now_us() : 0.0;
            sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(ane_y_arr[i]), ane_yst_a[i],
                            (const _Float16 *)P->ffn_y16.contents, (_Float16 *)shm->send_buf, T);
            if (g_prof) pf_cpu += (now_us() - tc1);
        }
        double tr1 = g_prof ? now_us() : 0.0;
        uint64_t s2 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);

        // Hide next layer's mixer Metal command buffer encoding completely behind RDMA #2!
        if (i + 1 < R->n_layers) {
            @autoreleasepool {
                cb_mix = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> en = [cb_mix computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixer(en, P, &R->L[i + 1], R->Lmax, xbuf, mix_send, req->p0, &tp, &ap);
                [en endEncoding];
            }
        }

        if (use_exch16) {
            uint32_t sp2 = shmWaitExchange16(shm, s2);
            double tc2 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_rdma += (tc2 - tr1);
            const _Float16 *r2_lo = (const _Float16 *)shm->recv_buf[sp2 & 0xffu];
            const _Float16 *r2_hi = (const _Float16 *)shm->recv_buf[(sp2 >> 8) & 0xffu];
            if (i + 1 < R->n_layers) {
                add3InPlaceInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r2_lo, r2_hi, dec_inv_p);
            } else {
                add3AndPackANESplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r2_lo, r2_hi,
                                      (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
            }
            shmRelease(shm, s2);
            if (g_prof) pf_cpu += (now_us() - tc2);
        } else {
            uint32_t sl2 = shmWaitExchange(shm, s2);
            double tc2 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_rdma += (tc2 - tr1);
            const _Float16 *r_ptr2 = (const _Float16 *)shm->recv_buf[sl2];
            if (i + 1 < R->n_layers) {
                add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2, dec_inv_p, T);
            } else {
                add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2,
                               (_Float16 *)CAI.buf_addr(hx_buf), hx_st, T);
            }
            shmRelease(shm, s2);
            if (g_prof) pf_cpu += (now_us() - tc2);
        }

        if (next_tap < TP2_NTAPS && i == TAP_LAYERS[next_tap]) {
            if (ctrl) captureTap((const uint16_t *)xbuf.contents, ctrl->taps, next_tap, T);
            if (g_gd.ready) captureTapRank((const uint16_t *)xbuf.contents, next_tap, T);
            next_tap++;
        }
    }
    atomic_store_explicit(&g_gpu_busy, 0, memory_order_release);
    double t_lay = now_us();
    if (g_prof) {
        uint64_t cnt = ++g_prof_cnt;
        if (g_prof >= 2 || (cnt & 7u) == 1u) {
            double wl = (t_lay - t0) / 1e3;
            printf("PROF R%d VERIFY p0=%u T=%d | wall=%.1f ms | gpu_mix=%.1f gpu_ffn=%.1f (gpu=%.0f%%) | ane=%.1f | rdma=%.1f | cpu=%.1f\n",
                   R->rank, req->p0, T, wl, pf_gmix / 1e3, pf_gffn / 1e3,
                   100.0 * (pf_gmix + pf_gffn) / fmax(t_lay - t0, 1.0), pf_ane / 1e3, pf_rdma / 1e3, pf_cpu / 1e3);
            fflush(stdout);
        }
    }

    if (g_pre_kv && g_gd.ready && g_m4.ready && g_ane_started && (T == 8 || T == 16)) {
        const uint16_t *t0p = g_gd.last_taps_rank;
        const uint16_t *t1p = (T == 16) ? (g_gd.last_taps_rank + 8u * 12800u) : NULL;
        runHeadWithPreDraftKv(P8 ? P8 : P_all, shm, seq, mix_send, T, h_bind, t0p, t1p, g_active_slot, (T == 16) ? g_active_slot : -1);
    } else {
        if (CAI.run(1, &h_bind, NULL, err, sizeof err) != 0) die("ANE head: %s", err);
    }

    BestTok best[TP2_MAX_T];
    uint32_t topk_req = (req->flags & TP2_VFLAG_TOPK_RDMA)
        ? ((req->flags >> TP2_VFLAG_TOPK_SHIFT) & TP2_VFLAG_TOPK_MASK) : 0u;
    size_t topk_bytes = (size_t)T * (size_t)topk_req * sizeof(BestTok);
    if (topk_req >= 1u && topk_req <= 1024u && topk_bytes <= (size_t)msgBytes) {
        // Distributed NEON top-K piggybacked on the single existing head RDMA exchange (0 TCP bytes, 0 extra RDMA!)
        BestTok *loc_tk = (BestTok *)shm->send_buf;
        localHeadTopKBuf(hy_f16, hy_st, R->rank, T, (int)topk_req, loc_tk);
        const BestTok *peer_tk;
        if (use_exch16 && topk_bytes > 81920u) {
            uint32_t sph = shmExchange16(shm, seq, msgBytes);
            memcpy(shm->recv16_buf, shm->recv_buf[sph & 0xffu], 81920u);
            memcpy(shm->recv16_buf + 81920u, shm->recv_buf[(sph >> 8) & 0xffu], 81920u);
            peer_tk = (const BestTok *)shm->recv16_buf;
        } else {
            uint32_t slh = shmExchange(shm, seq, use_exch16 ? 81920u : msgBytes);
            peer_tk = (const BestTok *)shm->recv_buf[slh];
        }
        if (R->rank == 0 && ctrl) {
            uint32_t *out_ids  = (uint32_t *)ctrl->xfer;
            float    *out_vals = (float *)(ctrl->xfer + (size_t)T * (size_t)topk_req * sizeof(uint32_t));
            for (int t = 0; t < T; t++) {
                mergeTopKRow(loc_tk + (size_t)t * topk_req, peer_tk + (size_t)t * topk_req,
                             (int)topk_req, out_ids + (size_t)t * topk_req, out_vals + (size_t)t * topk_req,
                             &best[t]);
            }
        } else {
            for (int t = 0; t < T; t++) {
                BestTok a = loc_tk[(size_t)t * topk_req], b = peer_tk[(size_t)t * topk_req];
                best[t] = (b.val > a.val || (b.val == a.val && b.tok < a.tok)) ? b : a;
            }
        }
        shmRelease(shm, *seq);
    } else {
        localHeadArgmaxBuf(hy_f16, hy_st, R->rank, T, best);
        memcpy(shm->send_buf, best, (size_t)T * sizeof(BestTok));
        uint32_t slh = shmExchange(shm, seq, use_exch16 ? 81920u : msgBytes);
        const BestTok *peer_b = (const BestTok *)shm->recv_buf[slh];
        for (int t = 0; t < T; t++) if (peer_b[t].val > best[t].val) best[t] = peer_b[t];
        shmRelease(shm, *seq);
    }

    // Optional full [T, VOCAB] fp16 logits gather (fallback when top_k==0 or top_k>1024 or plain call())
    if (req->flags & TP2_VFLAG_LOGITS) {
        const uint16_t *hy = (const uint16_t *)CAI.buf_addr(hy_buf);
        uint32_t half_bytes = (uint32_t)((size_t)T * TP2_V_HALF * 2);
        if (R->rank == 0) {
            for (int t = 0; t < T; t++) {
                memcpy(ctrl->logits + (size_t)t * TP2_VOCAB,
                       hy + (size_t)t * hy_st, (size_t)TP2_V_HALF * 2);
            }
            // Receive Rank 1's [T, V_HALF] fp16 into shm->bulk_buf and scatter into second half
            uint64_t s = ++(*seq);
            atomic_store_explicit(&shm->cmd_op, HELPER_OP_TCP_RECV, memory_order_relaxed);
            atomic_store_explicit(&shm->cmd_bytes, half_bytes, memory_order_relaxed);
            atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
            while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {}
            const uint16_t *r1_lg = (const uint16_t *)shm->bulk_buf;
            for (int t = 0; t < T; t++) {
                memcpy(ctrl->logits + (size_t)t * TP2_VOCAB + TP2_V_HALF,
                       r1_lg + (size_t)t * TP2_V_HALF, (size_t)TP2_V_HALF * 2);
            }
        } else {
            uint16_t *dst = (uint16_t *)shm->bulk_buf;
            for (int t = 0; t < T; t++) {
                memcpy(dst + (size_t)t * TP2_V_HALF,
                       hy + (size_t)t * hy_st, (size_t)TP2_V_HALF * 2);
            }
            uint64_t s = ++(*seq);
            atomic_store_explicit(&shm->cmd_op, HELPER_OP_TCP_SEND, memory_order_relaxed);
            atomic_store_explicit(&shm->cmd_bytes, half_bytes, memory_order_relaxed);
            atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
            while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {}
        }
    }

    double t_end = now_us();
    if (resp) {
        resp->status = 0;
        resp->T = (uint32_t)T;
        resp->Lmax = R->Lmax;
        for (int t = 0; t < T; t++) { resp->argmax[t] = best[t].tok; resp->maxval[t] = best[t].val; }
        resp->ms_layers = (float)((t_lay - t0) / 1e3);
        resp->ms_head   = (float)((t_end - t_lay) / 1e3);
        resp->ms_total  = (float)((t_end - t0) / 1e3);
    }
}

// ---- Batched B=2 x T=8 (=T=16) Verify across two resident slots (Metal 4 + pure_gpu_ffn / ANE T=16 + EXCH16!) ------
static void runVerifyBatch2(id<MTLCommandQueue> q, PipeT *P, PipeT *P8, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                            id<MTLBuffer> xbuf, id<MTLBuffer> mix_send, Tp2CtrlShm *ctrl,
                            const Tp2Req *req, Tp2Resp *resp) {
    if (@available(macOS 26.0, *)) {
        kaTouch();
        if (g_gd.ready) {
            waitPreKvCPU(P8 ? P8 : P);
            g_gd.pre_kv_valid = 0;
            for (int k = 0; k < 4; k++) g_gd.pre_kv_slot[k] = -1;
        }
        int sa = (int)(req->layer & 0xFFu);
        int sb = (int)((req->layer >> 8) & 0xFFu);
        Tp2Slot *SA = &g_slots[sa];
        Tp2Slot *SB = &g_slots[sb];
        uint32_t p0A = req->p0;
        uint32_t p0B = req->count;
        // Both slots populate T=8 pend_* layouts, so future commits MUST use P8 (T=8)!
        SA->last_T = 8;
        SB->last_T = 8;
        if (g_active_slot == sa || g_active_slot == sb) R->last_T = 8;

        if (g_pend_cm.valid) flushPendingCommit(q, P, P8, R);
        PendCommit4 cm4_use = {0};
        if (g_pend_cm4.valid) {
            cm4_use = g_pend_cm4;
            g_pend_cm4.valid = 0;
        }
        const PendCommit4 *cm4p = cm4_use.valid ? &cm4_use : NULL;

        int use_exch16 = R->has_dyn_t8;
        uint32_t msgBytes = (uint32_t)(TP2_HID * 16 * 2);
        uint32_t dummy_cp[16] = {0};
        TreeGDNPrm tpA, tpB; AttnPrm apA, apB;
        buildTreePrm(&tpA, &apA, req->parent,     dummy_cp, 1, 8);
        buildTreePrm(&tpB, &apB, req->parent + 8, dummy_cp, 1, 8);
        fillRoPEForDepths((float *)P->cs.contents,               p0A, req->depth,     8);
        fillRoPEForDepths((float *)P->cs.contents + 8 * 64 * 2,  p0B, req->depth + 8, 8);

        void *hx_buf   = R->head_x;
        void *hy_buf   = R->head_y;
        void *h_bind   = R->head_bind;
        int64_t hx_st  = R->head_xst;
        int64_t hy_st  = R->head_yst;
        const _Float16 *hy_f16 = (const _Float16 *)CAI.buf_addr(hy_buf);

        char err[2048] = {0};
        double t0 = now_us();
        double pf_gmix = 0.0, pf_gffn = 0.0, pf_ane = 0.0, pf_rdma = 0.0, pf_cpu = 0.0;
        int next_tap = 0;
        float *dec_inv_p = (float *)P->dec_inv.contents;
        computeRmsInvDec((const _Float16 *)xbuf.contents, dec_inv_p, 16);
        int pure_gpu = R->pure_gpu_ffn;

        atomic_store_explicit(&g_gpu_busy, 1, memory_order_release);

        [g_m4.alloc[0] reset];
        [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
        {
            id<MTL4ComputeCommandEncoder> e0 = [g_m4.cb[0] computeCommandEncoder];
            [e0 setArgumentTable:g_m4.at[0]];
            M4Enc m0 = {e0, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
            encodeHalfMixerBatch2M4(&m0, P, P8, &R->L[0], 0, SA, SB, xbuf, mix_send,
                                    p0A, &tpA, &apA, p0B, &tpB, &apB, cm4p);
            [e0 endEncoding];
        }
        [g_m4.cb[0] endCommandBuffer];

        if (g_m4.cm_need_gpu_wait && g_m4.cm_ev_val > 0 && g_m4.cm_ev_obj != nil) {
            [g_m4.q4 waitForEvent:g_m4.cm_ev_obj value:g_m4.cm_ev_val];
            g_m4.cm_need_gpu_wait = 0;
        }

        uint64_t ev_m = ++P->spin_val;
        id<MTL4CommandBuffer> cbm0 = g_m4.cb[0];
        [g_m4.q4 commit:&cbm0 count:1];
        [g_m4.q4 signalEvent:P->spin_ev value:ev_m];

        for (int i = 0; i < R->n_layers; i++) {
            double tg0 = g_prof ? now_us() : 0.0;
            [g_m4.alloc[1] reset];
            [g_m4.cb[1] beginCommandBufferWithAllocator:g_m4.alloc[1]];
            {
                id<MTL4ComputeCommandEncoder> ef = [g_m4.cb[1] computeCommandEncoder];
                [ef setArgumentTable:g_m4.at[1]];
                M4Enc mf = {ef, g_m4.at[1], (uint8_t *)g_m4.cbuf[1].contents, g_m4.cbuf[1].gpuAddress, 0u};
                encodeGpuFFNSliceM4(&mf, P, &R->L[i], xbuf, pure_gpu ? mix_send : P->ffn_y16);
                [ef endEncoding];
            }
            [g_m4.cb[1] endCommandBuffer];

            while (P->spin_ev.signaledValue < ev_m) {}
            if (g_prof) pf_gmix += (now_us() - tg0);

            double tr0 = g_prof ? now_us() : 0.0;
            uint64_t s1 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);
            uint64_t ev_f = ++P->spin_val;
            id<MTL4CommandBuffer> cbf4 = g_m4.cb[1];
            if (use_exch16) {
                uint32_t sp1 = shmWaitExchange16(shm, s1);
                double tc0 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc0 - tr0);
                const _Float16 *r1_lo = (const _Float16 *)shm->recv_buf[sp1 & 0xffu];
                const _Float16 *r1_hi = (const _Float16 *)shm->recv_buf[(sp1 >> 8) & 0xffu];
                if (pure_gpu) {
                    add3InPlaceInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r1_lo, r1_hi, dec_inv_p);
                } else {
                    add3AndPackANEInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                                             r1_lo, r1_hi, (_Float16 *)CAI.buf_addr(R->ane_x[i]), R->ane_xst[i], dec_inv_p);
                }
                [g_m4.q4 commit:&cbf4 count:1];
                [g_m4.q4 signalEvent:P->spin_ev value:ev_f];
                shmRelease(shm, s1);
                if (g_prof) pf_cpu += (now_us() - tc0);
            } else {
                uint32_t sl1 = shmWaitExchange(shm, s1);
                double tc0 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc0 - tr0);
                const _Float16 *r1_p = (const _Float16 *)shm->recv_buf[sl1];
                if (pure_gpu) {
                    add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r1_p, dec_inv_p, 16);
                } else {
                    add3AndPackANEInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                                      r1_p, (_Float16 *)CAI.buf_addr(R->ane_x[i]), R->ane_xst[i], dec_inv_p, 16);
                }
                [g_m4.q4 commit:&cbf4 count:1];
                [g_m4.q4 signalEvent:P->spin_ev value:ev_f];
                shmRelease(shm, s1);
                if (g_prof) pf_cpu += (now_us() - tc0);
            }

            double tf0 = g_prof ? now_us() : 0.0;
            uint64_t ane_seq = 0;
            if (!pure_gpu) {
                if (g_ane_started) ane_seq = aneEnqueuePrepacked(R->ane_bind[i], i);
                else if (CAI.run(1, &R->ane_bind[i], NULL, err, sizeof err) != 0) die("ANE B2 L%d: %s", i, err);
            }
            if (i + 1 < R->n_layers) {
                [g_m4.alloc[0] reset];
                [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
                {
                    id<MTL4ComputeCommandEncoder> en = [g_m4.cb[0] computeCommandEncoder];
                    [en setArgumentTable:g_m4.at[0]];
                    M4Enc mn = {en, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
                    encodeHalfMixerBatch2M4(&mn, P, P8, &R->L[i + 1], i + 1, SA, SB, xbuf, mix_send,
                                            p0A, &tpA, &apA, p0B, &tpB, &apB, cm4p);
                    [en endEncoding];
                }
                [g_m4.cb[0] endCommandBuffer];
            }
            while (P->spin_ev.signaledValue < ev_f) {}
            if (g_prof) pf_gffn += (now_us() - tf0);
            if (ane_seq > 0) aneWaitSeq(ane_seq, g_prof ? &pf_ane : NULL, NULL);

            if (!pure_gpu) {
                double tc1 = g_prof ? now_us() : 0.0;
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(R->ane_y[i]), R->ane_yst[i],
                                (const _Float16 *)P->ffn_y16.contents, (_Float16 *)shm->send_buf, 16);
                if (g_prof) pf_cpu += (now_us() - tc1);
            }
            double tr1 = g_prof ? now_us() : 0.0;
            uint64_t s2 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);
            if (use_exch16) {
                uint32_t sp2 = shmWaitExchange16(shm, s2);
                double tc2 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc2 - tr1);
                const _Float16 *r2_lo = (const _Float16 *)shm->recv_buf[sp2 & 0xffu];
                const _Float16 *r2_hi = (const _Float16 *)shm->recv_buf[(sp2 >> 8) & 0xffu];
                if (i + 1 < R->n_layers) {
                    add3InPlaceInvSplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r2_lo, r2_hi, dec_inv_p);
                    ev_m = ++P->spin_val;
                    id<MTL4CommandBuffer> cbm = g_m4.cb[0];
                    [g_m4.q4 commit:&cbm count:1];
                    [g_m4.q4 signalEvent:P->spin_ev value:ev_m];
                } else {
                    add3AndPackANESplit16((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r2_lo, r2_hi,
                                          (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
                }
                shmRelease(shm, s2);
                if (g_prof) pf_cpu += (now_us() - tc2);
            } else {
                uint32_t sl2 = shmWaitExchange(shm, s2);
                double tc2 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma += (tc2 - tr1);
                const _Float16 *r_ptr2 = (const _Float16 *)shm->recv_buf[sl2];
                if (i + 1 < R->n_layers) {
                    add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2, dec_inv_p, 16);
                    ev_m = ++P->spin_val;
                    id<MTL4CommandBuffer> cbm = g_m4.cb[0];
                    [g_m4.q4 commit:&cbm count:1];
                    [g_m4.q4 signalEvent:P->spin_ev value:ev_m];
                } else {
                    add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2,
                                   (_Float16 *)CAI.buf_addr(hx_buf), hx_st, 16);
                }
                shmRelease(shm, s2);
                if (g_prof) pf_cpu += (now_us() - tc2);
            }
            if (next_tap < TP2_NTAPS && i == TAP_LAYERS[next_tap]) {
                if (ctrl) captureTap((const uint16_t *)xbuf.contents, ctrl->taps, next_tap, 16);
                if (g_gd.ready) {
                    captureTapRankRange((const uint16_t *)xbuf.contents, next_tap, 16, 0, 8, SA->d_last_taps);
                    captureTapRankRange((const uint16_t *)xbuf.contents, next_tap, 16, 8, 8, SB->d_last_taps);
                }
                next_tap++;
            }
        }
        if (cm4p && P8 && P8->g_rec_cm_qkh_b2) {
            Tp2Slot *Sb2[2] = {SA, SB};
            int s2ids[2] = {sa, sb};
            for (int b = 0; b < 2; b++) {
                int fused = 0;
                for (int cb = 0; cb < cm4p->B; cb++) {
                    if (&g_slots[cm4p->sids[cb]] == Sb2[b]) { fused = 1; break; }
                }
                if (!fused) continue;
                for (int i = 0; i < R->n_layers; i++) {
                    if (!R->L[i].is_attn) {
                        id<MTLBuffer> tk = Sb2[b]->gdn_pkh[i];  Sb2[b]->gdn_pkh[i]  = Sb2[b]->gdn_pkh_alt[i];  Sb2[b]->gdn_pkh_alt[i]  = tk;
                        id<MTLBuffer> td = Sb2[b]->gdn_pdec[i]; Sb2[b]->gdn_pdec[i] = Sb2[b]->gdn_pdec_alt[i]; Sb2[b]->gdn_pdec_alt[i] = td;
                        if (g_active_slot == s2ids[b]) {
                            R->L[i].pend_kh  = Sb2[b]->gdn_pkh[i];
                            R->L[i].pend_dec = Sb2[b]->gdn_pdec[i];
                        }
                    }
                }
            }
        }
        atomic_store_explicit(&g_gpu_busy, 0, memory_order_release);
        double t_lay = now_us();
        if (g_prof) {
            uint64_t cnt = ++g_prof_cnt;
            if (g_prof >= 2 || (cnt & 7u) == 1u) {
                double wl = (t_lay - t0) / 1e3;
                printf("PROF R%d VERIFY_B2 s=(%d,%d) p0=(%u,%u) | wall=%.1f ms | gpu_mix=%.1f gpu_ffn=%.1f (gpu=%.0f%%) | ane=%.1f | rdma=%.1f | cpu=%.1f\n",
                       R->rank, sa, sb, p0A, p0B, wl, pf_gmix / 1e3, pf_gffn / 1e3,
                       100.0 * (pf_gmix + pf_gffn) / fmax(t_lay - t0, 1.0), pf_ane / 1e3, pf_rdma / 1e3, pf_cpu / 1e3);
                fflush(stdout);
            }
        }

        // Overlap BOTH slotA (ch=0) and slotB (ch=1) drafter fc + 5L K/V behind 2-ANE head_T16!
        if (g_pre_kv && g_gd.ready && g_m4.ready && g_ane_started) {
            runHeadWithPreDraftKv(P8, shm, seq, mix_send, 16, h_bind, SA->d_last_taps, SB->d_last_taps, sa, sb);
        } else {
            if (CAI.run(1, &h_bind, NULL, err, sizeof err) != 0) die("ANE head B2: %s", err);
        }

        BestTok best[TP2_MAX_T];
        uint32_t topk_req = (req->flags & TP2_VFLAG_TOPK_RDMA)
            ? ((req->flags >> TP2_VFLAG_TOPK_SHIFT) & TP2_VFLAG_TOPK_MASK) : 0u;
        size_t topk_bytes = (size_t)16 * (size_t)topk_req * sizeof(BestTok);
        if (topk_req >= 1u && topk_req <= 1024u && topk_bytes <= (size_t)msgBytes) {
            BestTok *loc_tk = (BestTok *)shm->send_buf;
            localHeadTopKBuf(hy_f16, hy_st, R->rank, 16, (int)topk_req, loc_tk);
            const BestTok *peer_tk;
            if (use_exch16 && topk_bytes > 81920u) {
                uint32_t sph = shmExchange16(shm, seq, msgBytes);
                memcpy(shm->recv16_buf, shm->recv_buf[sph & 0xffu], 81920u);
                memcpy(shm->recv16_buf + 81920u, shm->recv_buf[(sph >> 8) & 0xffu], 81920u);
                peer_tk = (const BestTok *)shm->recv16_buf;
            } else {
                uint32_t slh = shmExchange(shm, seq, use_exch16 ? 81920u : msgBytes);
                peer_tk = (const BestTok *)shm->recv_buf[slh];
            }
            if (R->rank == 0 && ctrl) {
                uint32_t *out_ids  = (uint32_t *)ctrl->xfer;
                float    *out_vals = (float *)(ctrl->xfer + (size_t)16 * (size_t)topk_req * sizeof(uint32_t));
                for (int t = 0; t < 16; t++) {
                    mergeTopKRow(loc_tk + (size_t)t * topk_req, peer_tk + (size_t)t * topk_req,
                                 (int)topk_req, out_ids + (size_t)t * topk_req, out_vals + (size_t)t * topk_req,
                                 &best[t]);
                }
            } else {
                for (int t = 0; t < 16; t++) {
                    BestTok a = loc_tk[(size_t)t * topk_req], b = peer_tk[(size_t)t * topk_req];
                    best[t] = (b.val > a.val || (b.val == a.val && b.tok < a.tok)) ? b : a;
                }
            }
            shmRelease(shm, *seq);
        } else {
            localHeadArgmaxBuf(hy_f16, hy_st, R->rank, 16, best);
            memcpy(shm->send_buf, best, (size_t)16 * sizeof(BestTok));
            uint32_t slh = shmExchange(shm, seq, use_exch16 ? 81920u : msgBytes);
            const BestTok *peer_b = (const BestTok *)shm->recv_buf[slh];
            for (int t = 0; t < 16; t++) if (peer_b[t].val > best[t].val) best[t] = peer_b[t];
            shmRelease(shm, *seq);
        }

        if (req->flags & TP2_VFLAG_LOGITS) {
            const uint16_t *hy = (const uint16_t *)CAI.buf_addr(hy_buf);
            uint32_t half_bytes = (uint32_t)((size_t)16 * TP2_V_HALF * 2);
            if (R->rank == 0) {
                for (int t = 0; t < 16; t++) {
                    memcpy(ctrl->logits + (size_t)t * TP2_VOCAB, hy + (size_t)t * hy_st, (size_t)TP2_V_HALF * 2);
                }
                uint64_t s = ++(*seq);
                atomic_store_explicit(&shm->cmd_op, HELPER_OP_TCP_RECV, memory_order_relaxed);
                atomic_store_explicit(&shm->cmd_bytes, half_bytes, memory_order_relaxed);
                atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
                while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {}
                const uint16_t *r1_lg = (const uint16_t *)shm->bulk_buf;
                for (int t = 0; t < 16; t++) {
                    memcpy(ctrl->logits + (size_t)t * TP2_VOCAB + TP2_V_HALF, r1_lg + (size_t)t * TP2_V_HALF, (size_t)TP2_V_HALF * 2);
                }
            } else {
                uint16_t *dst = (uint16_t *)shm->bulk_buf;
                for (int t = 0; t < 16; t++) {
                    memcpy(dst + (size_t)t * TP2_V_HALF, hy + (size_t)t * hy_st, (size_t)TP2_V_HALF * 2);
                }
                uint64_t s = ++(*seq);
                atomic_store_explicit(&shm->cmd_op, HELPER_OP_TCP_SEND, memory_order_relaxed);
                atomic_store_explicit(&shm->cmd_bytes, half_bytes, memory_order_relaxed);
                atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
                while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {}
            }
        }

        double t_end = now_us();
        if (resp) {
            resp->status = 0;
            resp->T = 16u;
            resp->Lmax = R->Lmax;
            for (int t = 0; t < 16; t++) { resp->argmax[t] = best[t].tok; resp->maxval[t] = best[t].val; }
            resp->ms_layers = (float)((t_lay - t0) / 1e3);
            resp->ms_head   = (float)((t_end - t_lay) / 1e3);
            resp->ms_total  = (float)((t_end - t0) / 1e3);
        }
    }
}

// ---- Batched B=2..4 x T=8 (=T=32) Verify in ONE 64-layer pass (Metal 4 + pure_gpu_ffn + single-WR EXCH32!) --------
static void runVerifyBatch4(id<MTLCommandQueue> q, PipeT *P32, PipeT *P, PipeT *P8, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                            id<MTLBuffer> xbuf32, id<MTLBuffer> mix_send32, id<MTLBuffer> mix_send16, Tp2CtrlShm *ctrl,
                            const Tp2Req *req, const Tp2Batch4VerifyHdr *hdr, Tp2Resp *resp) {
    if (@available(macOS 26.0, *)) {
        kaTouch();
        if (g_gd.ready) {
            waitPreKvCPU(P8 ? P8 : P);
            g_gd.pre_kv_valid = 0;
            for (int k = 0; k < 4; k++) g_gd.pre_kv_slot[k] = -1;
        }
        int B = (int)req->count;
        if (B < 2) B = 2;
        if (B > 4) B = 4;
        Tp2Slot *S[4];
        uint32_t p0[4];
        int sids[4];
        for (int b = 0; b < 4; b++) {
            int bi = (b < B) ? b : 0;
            sids[b] = (int)hdr->slot_ids[bi];
            S[b]    = &g_slots[sids[b]];
            p0[b]   = hdr->p0[bi];
            if (b < B) {
                S[b]->last_T = 8;
                if (g_active_slot == sids[b]) R->last_T = 8;
            }
        }
        if (g_pend_cm.valid) flushPendingCommit(q, P, P8, R);
        PendCommit4 cm4_use = {0};
        if (g_pend_cm4.valid) {
            cm4_use = g_pend_cm4;
            g_pend_cm4.valid = 0;
        }
        const PendCommit4 *cm4p = cm4_use.valid ? &cm4_use : NULL;

        uint32_t dummy_cp[16] = {0};
        TreeGDNPrm tp[4]; AttnPrm ap[4];
        for (int b = 0; b < B; b++) {
            buildTreePrm(&tp[b], &ap[b], hdr->parent + b * 8, dummy_cp, 1, 8);
            fillRoPEForDepths((float *)P32->cs.contents + b * 8 * 64 * 2, p0[b], hdr->depth + b * 8, 8);
        }

        void *hx_buf   = R->head_x;
        void *hy_buf   = R->head_y;
        void *h_bind   = R->head_bind;
        int64_t hx_st  = R->head_xst;
        int64_t hy_st  = R->head_yst;
        const _Float16 *hy_f16 = (const _Float16 *)CAI.buf_addr(hy_buf);

        char err[2048] = {0};
        double t0 = now_us();
        double pf_gmix = 0.0, pf_gffn = 0.0, pf_rdma = 0.0, pf_cpu = 0.0;
        int next_tap = 0;
        float *dec_inv_p = (float *)P32->dec_inv.contents;
        computeRmsInvDec32((const _Float16 *)xbuf32.contents, dec_inv_p);

        atomic_store_explicit(&g_gpu_busy, 1, memory_order_release);

        [g_m4.alloc[0] reset];
        [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
        {
            id<MTL4ComputeCommandEncoder> e0 = [g_m4.cb[0] computeCommandEncoder];
            [e0 setArgumentTable:g_m4.at[0]];
            M4Enc m0 = {e0, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
            encodeHalfMixerBatch4M4(&m0, P32, P8, &R->L[0], 0, B, S, xbuf32, mix_send32, p0, tp, ap, cm4p);
            [e0 endEncoding];
        }
        [g_m4.cb[0] endCommandBuffer];

        if (g_m4.cm_need_gpu_wait && g_m4.cm_ev_val > 0 && g_m4.cm_ev_obj != nil) {
            [g_m4.q4 waitForEvent:g_m4.cm_ev_obj value:g_m4.cm_ev_val];
            g_m4.cm_need_gpu_wait = 0;
        }

        uint64_t ev_m = ++P32->spin_val;
        id<MTL4CommandBuffer> cbm0 = g_m4.cb[0];
        [g_m4.q4 commit:&cbm0 count:1];
        [g_m4.q4 signalEvent:P32->spin_ev value:ev_m];

        int use_q8 = (g_rdma_q8 && g_t32_4sg == 1);
        for (int i = 0; i < R->n_layers; i++) {
            double tg0 = g_prof ? now_us() : 0.0;
            [g_m4.alloc[1] reset];
            [g_m4.cb[1] beginCommandBufferWithAllocator:g_m4.alloc[1]];
            {
                id<MTL4ComputeCommandEncoder> ef = [g_m4.cb[1] computeCommandEncoder];
                [ef setArgumentTable:g_m4.at[1]];
                M4Enc mf = {ef, g_m4.at[1], (uint8_t *)g_m4.cbuf[1].contents, g_m4.cbuf[1].gpuAddress, 0u};
                encodeGpuFFNSliceM4(&mf, P32, &R->L[i], xbuf32, mix_send32);
                [ef endEncoding];
            }
            [g_m4.cb[1] endCommandBuffer];

            while (P32->spin_ev.signaledValue < ev_m) {}
            if (g_prof) pf_gmix += (now_us() - tg0);

            double tr0 = g_prof ? now_us() : 0.0;
            uint64_t s1 = use_q8 ? shmStartExchange32Q8(shm, seq) : shmStartExchange32(shm, seq);
            if (use_q8) q8CpuPreWake();
            uint32_t sl1 = use_q8 ? shmWaitExchange32Q8(shm, s1) : shmWaitExchange32(shm, s1);
            double tc0 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_rdma += (tc0 - tr0);
            if (use_q8) {
                add3InPlaceInv32Q8((_Float16 *)xbuf32.contents, shm->pf_send_buf, shm->t32_recv_buf[sl1], dec_inv_p);
            } else {
                add3InPlaceInv32((_Float16 *)xbuf32.contents, (const _Float16 *)shm->pf_send_buf,
                                 (const _Float16 *)shm->t32_recv_buf[sl1], dec_inv_p);
            }
            uint64_t ev_f = ++P32->spin_val;
            id<MTL4CommandBuffer> cbf4 = g_m4.cb[1];
            [g_m4.q4 commit:&cbf4 count:1];
            [g_m4.q4 signalEvent:P32->spin_ev value:ev_f];
            shmRelease(shm, s1);
            if (g_prof) pf_cpu += (now_us() - tc0);

            double tf0 = g_prof ? now_us() : 0.0;
            if (i + 1 < R->n_layers) {
                [g_m4.alloc[0] reset];
                [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
                {
                    id<MTL4ComputeCommandEncoder> en = [g_m4.cb[0] computeCommandEncoder];
                    [en setArgumentTable:g_m4.at[0]];
                    M4Enc mn = {en, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
                    encodeHalfMixerBatch4M4(&mn, P32, P8, &R->L[i + 1], i + 1, B, S, xbuf32, mix_send32, p0, tp, ap, cm4p);
                    [en endEncoding];
                }
                [g_m4.cb[0] endCommandBuffer];
            }
            while (P32->spin_ev.signaledValue < ev_f) {}
            if (g_prof) pf_gffn += (now_us() - tf0);

            double tr1 = g_prof ? now_us() : 0.0;
            uint64_t s2 = use_q8 ? shmStartExchange32Q8(shm, seq) : shmStartExchange32(shm, seq);
            if (use_q8 && i + 1 < R->n_layers) q8CpuPreWake();
            uint32_t sl2 = use_q8 ? shmWaitExchange32Q8(shm, s2) : shmWaitExchange32(shm, s2);
            double tc2 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_rdma += (tc2 - tr1);
            if (i + 1 < R->n_layers) {
                if (use_q8) {
                    add3InPlaceInv32Q8((_Float16 *)xbuf32.contents, shm->pf_send_buf, shm->t32_recv_buf[sl2], dec_inv_p);
                } else {
                    add3InPlaceInv32((_Float16 *)xbuf32.contents, (const _Float16 *)shm->pf_send_buf,
                                     (const _Float16 *)shm->t32_recv_buf[sl2], dec_inv_p);
                }
                ev_m = ++P32->spin_val;
                id<MTL4CommandBuffer> cbm = g_m4.cb[0];
                [g_m4.q4 commit:&cbm count:1];
                [g_m4.q4 signalEvent:P32->spin_ev value:ev_m];
            } else {
                if (use_q8) {
                    add3AndPackANEHalf32Q8((_Float16 *)xbuf32.contents, shm->pf_send_buf, shm->t32_recv_buf[sl2],
                                           (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
                } else {
                    add3AndPackANEHalf32((_Float16 *)xbuf32.contents, (const _Float16 *)shm->pf_send_buf,
                                         (const _Float16 *)shm->t32_recv_buf[sl2], (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
                }
            }
            shmRelease(shm, s2);
            if (g_prof) pf_cpu += (now_us() - tc2);

            if (next_tap < TP2_NTAPS && i == TAP_LAYERS[next_tap]) {
                if (g_gd.ready) {
                    for (int b = 0; b < B; b++) {
                        captureTapRankRange((const uint16_t *)xbuf32.contents, next_tap, 32, b * 8, 8, S[b]->d_last_taps);
                    }
                }
                next_tap++;
            }
        }
        if (cm4p && P8 && P8->g_rec_cm_qkh_b2) {
            for (int b = 0; b < B; b++) {
                int fused = 0;
                for (int cb = 0; cb < cm4p->B; cb++) {
                    if (&g_slots[cm4p->sids[cb]] == S[b]) { fused = 1; break; }
                }
                if (!fused) continue;
                for (int i = 0; i < R->n_layers; i++) {
                    if (!R->L[i].is_attn) {
                        id<MTLBuffer> tk = S[b]->gdn_pkh[i];  S[b]->gdn_pkh[i]  = S[b]->gdn_pkh_alt[i];  S[b]->gdn_pkh_alt[i]  = tk;
                        id<MTLBuffer> td = S[b]->gdn_pdec[i]; S[b]->gdn_pdec[i] = S[b]->gdn_pdec_alt[i]; S[b]->gdn_pdec_alt[i] = td;
                        if (g_active_slot == sids[b]) {
                            R->L[i].pend_kh  = S[b]->gdn_pkh[i];
                            R->L[i].pend_dec = S[b]->gdn_pdec[i];
                        }
                    }
                }
            }
        }
        atomic_store_explicit(&g_gpu_busy, 0, memory_order_release);
        double t_lay = now_us();
        if (g_prof) {
            uint64_t cnt = ++g_prof_cnt;
            if (g_prof >= 2 || (cnt & 7u) == 1u) {
                double wl = (t_lay - t0) / 1e3;
                printf("PROF R%d VERIFY_B4 B=%d s=(%d,%d,%d,%d) | wall=%.1f ms | gpu_mix=%.1f gpu_ffn=%.1f (gpu=%.0f%%) | rdma=%.1f | cpu=%.1f\n",
                       R->rank, B, sids[0], sids[1], sids[2], sids[3], wl, pf_gmix / 1e3, pf_gffn / 1e3,
                       100.0 * (pf_gmix + pf_gffn) / fmax(t_lay - t0, 1.0), pf_rdma / 1e3, pf_cpu / 1e3);
                fflush(stdout);
            }
        }

        // Run 2 x head_T16 (half 0 = slots 0,1; half 1 = slots 2,(3)), each overlapping drafter pre_kv for its 2 slots!
        BestTok best[32];
        memset(best, 0, sizeof(best));
        uint32_t topk_req = (req->flags & TP2_VFLAG_TOPK_RDMA)
            ? ((req->flags >> TP2_VFLAG_TOPK_SHIFT) & TP2_VFLAG_TOPK_MASK) : 0u;
        int use_exch16 = R->has_dyn_t8;
        uint32_t msg16 = (uint32_t)(TP2_HID * 16 * 2);
        size_t tk_half_bytes = (size_t)16 * (size_t)topk_req * sizeof(BestTok);
        int do_topk = (topk_req >= 1u && topk_req <= 1024u && tk_half_bytes <= (size_t)msg16);
        uint32_t *out_tk_ids  = (R->rank == 0 && ctrl && do_topk) ? (uint32_t *)(ctrl->xfer + 256u) : NULL;
        float    *out_tk_vals = (R->rank == 0 && ctrl && do_topk) ? (float *)(ctrl->xfer + 256u + (size_t)32 * (size_t)topk_req * sizeof(uint32_t)) : NULL;

        int use_pkv = (g_pre_kv && g_gd.ready && g_m4.ready && g_ane_started);
        if (B >= 3 && g_ane_started) {
            // Pipelined 2-half head_T16: overlap half=0 Argmax/TopK+RDMA with half=1 ANE head_T16 + GPU pre_kv!
            int n_sl1 = B - 2;
            int n_tok1 = n_sl1 * 8;
            if (use_pkv) {
                runHeadWithPreDraftKvCh(P8, shm, seq, mix_send16, 16, h_bind,
                                        S[0]->d_last_taps, S[1]->d_last_taps, sids[0], sids[1], 0);
            } else {
                if (CAI.run(1, &h_bind, NULL, err, sizeof err) != 0) die("ANE head B4 h0: %s", err);
            }
            snapshotHy16(hy_f16, hy_st, 16);
            packHi16From32ToANE((const _Float16 *)xbuf32.contents, (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
            uint64_t h1_seq = aneEnqueuePrepacked(h_bind, -1);
            if (use_pkv) {
                runPreDraftKvOnlyCh(P8, shm, seq, mix_send16, n_tok1,
                                    S[2]->d_last_taps, (n_sl1 == 2) ? S[3]->d_last_taps : NULL,
                                    sids[2], (n_sl1 == 2) ? sids[3] : -1, 2);
            }
            processVerifyHalfHead(g_hy_snap, (int64_t)TP2_V_HALF, R->rank, shm, seq, use_exch16, msg16,
                                  do_topk, topk_req, 0, 16, best, out_tk_ids, out_tk_vals);
            aneWaitSeq(h1_seq, NULL, NULL);
            processVerifyHalfHead(hy_f16, hy_st, R->rank, shm, seq, use_exch16, msg16,
                                  do_topk, topk_req, 1, n_tok1, best, out_tk_ids, out_tk_vals);
        } else {
            for (int half = 0; half < 2; half++) {
                int n_sl = (half == 0) ? 2 : (B - 2);
                if (n_sl <= 0) break;
                int n_tok = n_sl * 8;
                int b0 = half * 2;
                if (half == 1) {
                    packHi16From32ToANE((const _Float16 *)xbuf32.contents, (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
                }
                if (use_pkv) {
                    runHeadWithPreDraftKvCh(P8, shm, seq, mix_send16, n_tok, h_bind,
                                            S[b0]->d_last_taps, (n_sl == 2) ? S[b0 + 1]->d_last_taps : NULL,
                                            sids[b0], (n_sl == 2) ? sids[b0 + 1] : -1, b0);
                } else {
                    if (CAI.run(1, &h_bind, NULL, err, sizeof err) != 0) die("ANE head B4 h%d: %s", half, err);
                }
                processVerifyHalfHead(hy_f16, hy_st, R->rank, shm, seq, use_exch16, msg16,
                                      do_topk, topk_req, half, n_tok, best, out_tk_ids, out_tk_vals);
            }
        }

        if (R->rank == 0 && ctrl) {
            uint32_t *am = (uint32_t *)ctrl->xfer;
            float    *mv = (float *)(ctrl->xfer + 128u);
            for (int t = 0; t < 32; t++) { am[t] = best[t].tok; mv[t] = best[t].val; }
        }
        double t_end = now_us();
        if (resp) {
            resp->status    = 0;
            resp->T         = (uint32_t)(B * 8);
            resp->Lmax      = R->Lmax;
            for (int t = 0; t < 16; t++) { resp->argmax[t] = best[t].tok; resp->maxval[t] = best[t].val; }
            resp->ms_layers = (float)((t_lay - t0) / 1e3);
            resp->ms_head   = (float)((t_end - t_lay) / 1e3);
            resp->ms_total  = (float)((t_end - t0) / 1e3);
        }
    }
}

// Distributed 2-ANE shared draft head (head_T8 on R0 [0..124K) || R1 [124K..248K)) + GCD NEON top-K + RDMA merge!
static void runDraftHead8(Rank64 *R, Tp2Shm *shm, uint64_t *seq, Tp2CtrlShm *ctrl,
                          const Tp2Req *req, Tp2Resp *resp) {
    double t0 = now_us();
    int n_depth = (int)req->count;
    int top_k   = (int)req->flags;
    if (n_depth < 1) n_depth = 1;
    if (n_depth > 8) n_depth = 8;
    if (top_k < 1) top_k = 16;
    if (top_k > 32) top_k = 32;

    void *hx_buf  = R->has_dyn_t8 ? R->head_x8    : R->head_x;
    void *hy_buf  = R->has_dyn_t8 ? R->head_y8    : R->head_y;
    void *h_bind  = R->has_dyn_t8 ? R->head_bind8 : R->head_bind;
    int64_t hx_st = R->has_dyn_t8 ? R->head_xst8  : R->head_xst;
    int64_t hy_st = R->has_dyn_t8 ? R->head_yst8  : R->head_yst;
    uint32_t msgBytes = (uint32_t)(TP2_HID * 8 * 2); // 81,920 B

    if (R->rank == 0) {
        memcpy(shm->send_buf, ctrl->emb, msgBytes);
        uint64_t sx = shmStartExchange(shm, seq, msgBytes);
        packToANE((const _Float16 *)ctrl->emb, (_Float16 *)CAI.buf_addr(hx_buf), hx_st, 8);
        shmWaitExchange(shm, sx);
        shmRelease(shm, sx);
    } else {
        uint32_t sl = shmExchange(shm, seq, msgBytes);
        packToANE((const _Float16 *)shm->recv_buf[sl], (_Float16 *)CAI.buf_addr(hx_buf), hx_st, 8);
        shmRelease(shm, *seq);
    }

    char err[2048] = {0};
    if (CAI.run(1, &h_bind, NULL, err, sizeof err) != 0) die("ANE draft_head: %s", err);

    BestTok *loc_tk = (BestTok *)shm->send_buf;
    localHeadTopKBuf((const _Float16 *)CAI.buf_addr(hy_buf), hy_st, R->rank, n_depth, top_k, loc_tk);
    uint32_t slh = shmExchange(shm, seq, msgBytes);
    if (R->rank == 0 && ctrl) {
        const BestTok *peer_tk = (const BestTok *)shm->recv_buf[slh];
        uint32_t *out_ids  = (uint32_t *)ctrl->xfer;
        float    *out_vals = (float *)(ctrl->xfer + (size_t)n_depth * (size_t)top_k * sizeof(uint32_t));
        for (int d = 0; d < n_depth; d++) {
            BestTok dummy_best;
            mergeTopKRow(loc_tk + (size_t)d * top_k, peer_tk + (size_t)d * top_k,
                         top_k, out_ids + (size_t)d * top_k, out_vals + (size_t)d * top_k, &dummy_best);
        }
    }
    shmRelease(shm, *seq);

    if (resp) {
        float ms = (float)((now_us() - t0) / 1e3);
        resp->status = 0;
        resp->T = (uint32_t)n_depth;
        resp->Lmax = R->Lmax;
        resp->ms_head = ms;
        resp->ms_total = ms;
    }
}

// ---- TP2 Metal 4 GPU DFlash2 Drafter Sync & Step (5L TP2 GPU + Direct 2-ANE head_T8 + Fused Commit!) ---------------
static void copyRankKvToRing(DLayer *L, const uint16_t *src_k, const uint16_t *src_v) {
    uint16_t *dk = (uint16_t *)L->ring_K.contents;
    uint16_t *dv = (uint16_t *)L->ring_V.contents;
    for (int kh = 0; kh < 4; kh++) {
        memcpy(dk + (size_t)kh * 2056u * 128u, src_k + (size_t)kh * 2048u * 128u, 2048u * 128u * 2u);
        memcpy(dv + (size_t)kh * 2056u * 128u, src_v + (size_t)kh * 2048u * 128u, 2048u * 128u * 2u);
    }
}

static void runDraftSync(Rank64 *R, Tp2Shm *shm, uint64_t *seq, Tp2CtrlShm *ctrl,
                         const Tp2Req *req, Tp2Resp *resp) {
    double t0 = now_us();
    int any_pkv = 0;
    for (int k = 0; k < 4; k++) {
        if (g_gd.pre_kv_slot[k] == g_active_slot) g_gd.pre_kv_slot[k] = -1;
        if (g_gd.pre_kv_slot[k] >= 0) any_pkv = 1;
    }
    if (!any_pkv) g_gd.pre_kv_valid = 0;
    uint32_t ack = 0xA5A50001u;
    if ((req->flags & 1u) != 0u) {
        resetGpuDrafter(&g_gd);
        if (R->rank == 0) shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
        else              shmSendBulk(shm, seq, &ack, sizeof ack);
    } else {
        const size_t sp_b = 2048u * sizeof(int64_t);   // 16,384 B
        const size_t kv_b = 4u * 2048u * 128u * 2u;    // 2,097,152 B (2 MiB)
        const size_t lay_rank_b = 2u * kv_b;           // 4,194,304 B (4 MiB == SHM_BULK_BYTES)
        if (R->rank == 0) {
            memcpy(g_gd.slot_pos, ctrl->xfer, sp_b);
            shmSendBulk(shm, seq, ctrl->xfer, (uint32_t)sp_b);
            for (int l = 0; l < 5; l++) {
                const uint8_t *base = ctrl->xfer + sp_b + (size_t)l * (2u * lay_rank_b);
                shmSendBulk(shm, seq, base + lay_rank_b, (uint32_t)lay_rank_b);
                copyRankKvToRing(&g_gd.L[l], (const uint16_t *)base, (const uint16_t *)(base + kv_b));
            }
            shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
        } else {
            shmRecvBulk(shm, seq, g_gd.slot_pos, (uint32_t)sp_b, 0);
            for (int l = 0; l < 5; l++) {
                shmRecvBulk(shm, seq, shm->bulk_buf, (uint32_t)lay_rank_b, 0);
                copyRankKvToRing(&g_gd.L[l], (const uint16_t *)shm->bulk_buf, (const uint16_t *)(shm->bulk_buf + kv_b));
            }
            shmSendBulk(shm, seq, &ack, sizeof ack);
        }
    }
    if (resp) {
        resp->status = 0;
        resp->ms_total = (float)((now_us() - t0) / 1e3);
    }
}

static API_AVAILABLE(macos(26.0)) inline void m4DLut4Off(M4Enc *m, PipeT *Pd, const DLut4 *w,
                                                         id<MTLBuffer> x, id<MTLBuffer> y32, NSUInteger y32_off,
                                                         id<MTLBuffer> y16, uint32_t wf16) {
    uint32_t zero = 0u;
    if (Pd->T == 32 && g_t32_4sg == 2 && w->O >= 5120u && Pd->lut4_32) {
        [m->e setComputePipelineState:Pd->lut4_32];
        m4Buf(m, w->idx, 0, 0); m4Buf(m, w->lut, 0, 1); m4Buf(m, w->sc, 0, 2);
        m4Buf(m, x, 0, 3); m4Buf(m, g_gd.dummy, 0, 4); m4Buf(m, g_gd.dummy, 0, 5);
        m4Buf(m, y32, y32_off, 6); m4Buf(m, y16, 0, 7);
        m4Bytes(m, &w->O, 4, 8); m4Bytes(m, &w->K, 4, 9); m4Bytes(m, &zero, 4, 10);
        m4Bytes(m, &wf16, 4, 11);
        [m->e dispatchThreadgroups:MTLSizeMake(w->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    if (g_r20 && Pd->lut4_sg1_fr && Pd->lut4_2sg_fr && Pd->lut4_4sg_fr) {
        id<MTLComputePipelineState> pso = Pd->lut4_sg1_fr;
        NSUInteger nth = 32;
        if (w->O <= 2048u && w->K >= 5120u) { pso = Pd->lut4_4sg_fr; nth = 128; } // q/k/v: 4-SG constant LUT 8 KB!
        else if (w->O <= 5120u && !(Pd->T == 32 && g_t32_4sg == 1)) { pso = Pd->lut4_2sg_fr; nth = 64; }  // down/o/fc: 2-SG at T<=16, 1-SG at T=32!
        [m->e setComputePipelineState:pso];
        m4Buf(m, w->idx, 0, 0); m4Buf(m, w->lut, 0, 1); m4Buf(m, w->sc, 0, 2);
        m4Buf(m, x, 0, 3); m4Buf(m, g_gd.dummy, 0, 4); m4Buf(m, g_gd.dummy, 0, 5);
        m4Buf(m, y32, y32_off, 6); m4Buf(m, y16, 0, 7);
        m4Bytes(m, &w->O, 4, 8); m4Bytes(m, &w->K, 4, 9); m4Bytes(m, &zero, 4, 10);
        m4Bytes(m, &wf16, 4, 11);
        [m->e dispatchThreadgroups:MTLSizeMake(w->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        return;
    }
    id<MTLComputePipelineState> pso = Pd->lut4_32;
    NSUInteger nth = 32;
    if (w->O <= 2048u && w->K >= 5120u && Pd->lut4_4sg) { pso = Pd->lut4_4sg; nth = 128; }
    else if (g_draft_sg == 2 && w->K >= 2048u && Pd->lut4_2sg) { pso = Pd->lut4_2sg; nth = 64; }
    else if (g_draft_sg == 4 && w->K >= 2048u && Pd->lut4_4sg) { pso = Pd->lut4_4sg; nth = 128; }
    [m->e setComputePipelineState:pso];
    m4Buf(m, w->idx, 0, 0); m4Buf(m, w->lut, 0, 1); m4Buf(m, w->sc, 0, 2);
    m4Buf(m, x, 0, 3); m4Buf(m, g_gd.dummy, 0, 4); m4Buf(m, g_gd.dummy, 0, 5);
    m4Buf(m, y32, y32_off, 6); m4Buf(m, y16, 0, 7);
    m4Bytes(m, &w->O, 4, 8); m4Bytes(m, &w->K, 4, 9); m4Bytes(m, &zero, 4, 10); m4Bytes(m, &wf16, 4, 11);
    [m->e dispatchThreadgroups:MTLSizeMake(w->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
}
static API_AVAILABLE(macos(26.0)) inline void m4DLut4(M4Enc *m, PipeT *Pd, const DLut4 *w,
                                                      id<MTLBuffer> x, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    m4DLut4Off(m, Pd, w, x, y32, 0, y16, wf16);
}
static API_AVAILABLE(macos(26.0)) inline void m4DI8(M4Enc *m, PipeT *Pd, const DI8 *w, id<MTLBuffer> x, id<MTLBuffer> y32) {
    if (Pd->d_i8 && (w->O % 8u) == 0u && (w->K % 16u) == 0u) {
        [m->e setComputePipelineState:Pd->d_i8];
        m4Buf(m, w->w8, 0, 0); m4Buf(m, w->sc, 0, 1); m4Buf(m, x, 0, 2); m4Buf(m, y32, 0, 3);
        m4Bytes(m, &w->O, 4, 4); m4Bytes(m, &w->K, 4, 5);
        [m->e dispatchThreadgroups:MTLSizeMake(w->O / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    uint32_t zero = 0u;
    [m->e setComputePipelineState:Pd->i8];
    m4Buf(m, w->w8, 0, 0); m4Buf(m, w->sc, 0, 1); m4Buf(m, x, 0, 2);
    m4Buf(m, g_gd.dummy, 0, 3); m4Buf(m, g_gd.dummy, 0, 4); m4Buf(m, y32, 0, 5);
    m4Bytes(m, &w->O, 4, 6); m4Bytes(m, &w->K, 4, 7); m4Bytes(m, &zero, 4, 8);
    [m->e dispatchThreadgroups:MTLSizeMake(w->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static API_AVAILABLE(macos(26.0)) void encodeDraftCtxKvM4(M4Enc *m, PipeT *Pd, int n_rows, const uint32_t slots[8]) {
    float ms1 = 1.0f;
    [m->e setComputePipelineState:Pd->d_rms];
    m4Buf(m, g_gd.fused32, 0, 0); m4Buf(m, g_gd.hidden_norm, 0, 1);
    m4Buf(m, g_gd.fused16, 0, 2); m4Bytes(m, &ms1, 4, 3);
    [m->e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    // Dispatch ALL 5 layers' K and V projections concurrently into 5 separate 16 KB slices (1 barrier instead of 10!)
    const NSUInteger kv_stride = 512u * 8u * 4u;
    for (int l = 0; l < 5; l++) {
        DLayer *L = &g_gd.L[l];
        m4DLut4Off(m, Pd, &L->k, g_gd.fused16, g_gd.k32, (NSUInteger)l * kv_stride, g_gd.dummy, 0u);
        m4DLut4Off(m, Pd, &L->v, g_gd.fused16, g_gd.v32, (NSUInteger)l * kv_stride, g_gd.dummy, 0u);
    }
    m4Bar(m);
    for (int l = 0; l < 5; l++) {
        DLayer *L = &g_gd.L[l];
        [m->e setComputePipelineState:Pd->d_ckv];
        m4Buf(m, g_gd.k32, (NSUInteger)l * kv_stride, 0); m4Buf(m, g_gd.v32, (NSUInteger)l * kv_stride, 1);
        m4Buf(m, L->kn, 0, 2); m4Buf(m, g_gd.ccs, 0, 3);
        m4Bytes(m, slots, 32, 4); m4Buf(m, L->ring_K, 0, 5); m4Buf(m, L->ring_V, 0, 6);
        [m->e dispatchThreadgroups:MTLSizeMake(4, (NSUInteger)n_rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    m4Bar(m);
}

static API_AVAILABLE(macos(26.0)) void encodeDraftCtxKvIdxM4(M4Enc *m, PipeT *Pd, int n_rows,
                                                             const uint32_t slots[16], const uint32_t src_idx[16]) {
    const NSUInteger kv_stride = 512u * 8u * 4u;
    for (int l = 0; l < 5; l++) {
        DLayer *L = &g_gd.L[l];
        [m->e setComputePipelineState:Pd->d_ckv_idx];
        m4Buf(m, g_gd.pre_k32, (NSUInteger)l * kv_stride, 0); m4Buf(m, g_gd.pre_v32, (NSUInteger)l * kv_stride, 1);
        m4Buf(m, L->kn, 0, 2); m4Buf(m, g_gd.ccs, 0, 3);
        m4Bytes(m, slots, 64, 4); m4Buf(m, L->ring_K, 0, 5); m4Buf(m, L->ring_V, 0, 6);
        m4Bytes(m, src_idx, 64, 7);
        [m->e dispatchThreadgroups:MTLSizeMake(4, (NSUInteger)n_rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    m4Bar(m);
}

// Run drafter fc + RDMA + d_rms + 5L K/V projections (writes to pre_k32/v32 channels [ch_base .. ch_base+n_ch-1])!
static void runPreDraftKvOnlyCh(PipeT *Pd, Tp2Shm *shm, uint64_t *seq, id<MTLBuffer> mix_send, int T,
                                const uint16_t *taps0, const uint16_t *taps1, int slot0, int slot1, int ch_base) {
    if (@available(macOS 26.0, *)) {
        const uint32_t fcMsgBytes = (uint32_t)(TP2_HID * 8u * 2u);
        const NSUInteger kv_stride = 512u * 8u * 4u;
        const NSUInteger ch_stride = 5u * kv_stride;
        int n_ch = (T == 16 && taps1 != NULL) ? 2 : 1;
        uint64_t prev_kv_ev = g_gd.pre_kv_ev;
        g_gd.pre_kv_ev = 0;
        for (int ch = 0; ch < n_ch; ch++) {
            const uint16_t *tbase = (ch == 0) ? taps0 : taps1;
            uint16_t *fdst = (uint16_t *)g_gd.feat16.contents;
            dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_apply(4, par_q, ^(size_t sl) {
                size_t c0 = sl * 3200u, c1 = c0 + 3200u;
                for (size_t c = c0; c < c1; c++) {
                    uint16_t *d = fdst + c * 8u;
                    for (int j = 0; j < 8; j++) d[j] = tbase[(size_t)j * 12800u + c];
                }
            });
            [g_m4.alloc[0] reset];
            [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[0] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[0]];
                M4Enc m = {e, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
                m4DLut4(&m, Pd, &g_gd.fc, g_gd.feat16, g_gd.dummy, mix_send, 1u);
                [e endEncoding];
            }
            [g_m4.cb[0] endCommandBuffer];
            uint64_t ev_fc = ++Pd->spin_val;
            id<MTL4CommandBuffer> cbfc = g_m4.cb[0];
            [g_m4.q4 commit:&cbfc count:1];
            [g_m4.q4 signalEvent:Pd->spin_ev value:ev_fc];
            while (Pd->spin_ev.signaledValue < ev_fc) {}

            uint32_t sl = shmExchange(shm, seq, fcMsgBytes);
            if (prev_kv_ev > 0) {
                while (Pd->spin_ev.signaledValue < prev_kv_ev) {}
                prev_kv_ev = 0;
            }
            add2F16ToF32Scale16((const _Float16 *)shm->send_buf, (const _Float16 *)shm->recv_buf[sl],
                                (float *)g_gd.fused32.contents, TP2_HID * 8u);
            shmRelease(shm, *seq);

            [g_m4.alloc[1] reset];
            [g_m4.cb[1] beginCommandBufferWithAllocator:g_m4.alloc[1]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[1] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[1]];
                M4Enc m = {e, g_m4.at[1], (uint8_t *)g_m4.cbuf[1].contents, g_m4.cbuf[1].gpuAddress, 0u};
                float ms1 = 1.0f;
                [m.e setComputePipelineState:Pd->d_rms];
                m4Buf(&m, g_gd.fused32, 0, 0); m4Buf(&m, g_gd.hidden_norm, 0, 1);
                m4Buf(&m, g_gd.fused16, 0, 2); m4Bytes(&m, &ms1, 4, 3);
                [m.e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                m4Bar(&m);
                NSUInteger ch_off = (NSUInteger)(ch_base + ch) * ch_stride;
                for (int l = 0; l < 5; l++) {
                    DLayer *L = &g_gd.L[l];
                    m4DLut4Off(&m, Pd, &L->k, g_gd.fused16, g_gd.pre_k32, ch_off + (NSUInteger)l * kv_stride, g_gd.dummy, 0u);
                    m4DLut4Off(&m, Pd, &L->v, g_gd.fused16, g_gd.pre_v32, ch_off + (NSUInteger)l * kv_stride, g_gd.dummy, 0u);
                }
                [e endEncoding];
            }
            [g_m4.cb[1] endCommandBuffer];
            uint64_t ev_kv = ++Pd->spin_val;
            id<MTL4CommandBuffer> cbkv = g_m4.cb[1];
            [g_m4.q4 commit:&cbkv count:1];
            [g_m4.q4 signalEvent:Pd->spin_ev value:ev_kv];
            prev_kv_ev = ev_kv;
        }
        g_gd.pre_kv_ev = prev_kv_ev;
        g_gd.pre_kv_valid = (ch_base + n_ch) * 8;
        g_gd.pre_kv_slot[ch_base] = slot0;
        if (ch_base + 1 < 4) g_gd.pre_kv_slot[ch_base + 1] = (n_ch == 2) ? slot1 : -1;
    }
}

// Overlap drafter fc + RDMA + d_rms + 5L K/V projections behind 2-ANE head!
static void runHeadWithPreDraftKvCh(PipeT *Pd, Tp2Shm *shm, uint64_t *seq, id<MTLBuffer> mix_send, int T, void *h_bind,
                                    const uint16_t *taps0, const uint16_t *taps1, int slot0, int slot1, int ch_base) {
    if (@available(macOS 26.0, *)) {
        uint64_t h_seq = aneEnqueuePrepacked(h_bind, -1);
        runPreDraftKvOnlyCh(Pd, shm, seq, mix_send, T, taps0, taps1, slot0, slot1, ch_base);
        aneWaitSeq(h_seq, NULL, NULL);
    }
}

static void runHeadWithPreDraftKv(PipeT *Pd, Tp2Shm *shm, uint64_t *seq, id<MTLBuffer> mix_send, int T, void *h_bind,
                                  const uint16_t *taps0, const uint16_t *taps1, int slot0, int slot1) {
    runHeadWithPreDraftKvCh(Pd, shm, seq, mix_send, T, h_bind, taps0, taps1, slot0, slot1, 0);
}

static API_AVAILABLE(macos(26.0)) void encodeDraftAttnM4(M4Enc *m, PipeT *Pd, int l, int do_ctx_kv, int n_rows,
                                                         const uint32_t slots[16], const uint32_t src_idx[16],
                                                         const DraftAttnPrm *dap, id<MTLBuffer> mix_send) {
    DLayer *L = &g_gd.L[l];
    if (l == 0 && do_ctx_kv == 2 && n_rows > 0) {
        encodeDraftCtxKvIdxM4(m, Pd, n_rows, slots, src_idx);
    } else if (l == 0 && do_ctx_kv == 1 && n_rows > 0) {
        encodeDraftCtxKvM4(m, Pd, n_rows, slots);
    }
    if (l > 0) {
        [m->e setComputePipelineState:Pd->d_gc1_ss];
        m4Buf(m, g_gd.x32, 0, 0); m4Buf(m, g_gd.y16, 0, 1); m4Buf(m, g_gd.dyn32, 0, 2);
        m4Buf(m, g_gd.L[l - 1].mbase, 0, 3); m4Buf(m, g_gd.part_ss, 0, 4);
        [m->e dispatchThreadgroups:MTLSizeMake(20, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);
        [m->e setComputePipelineState:Pd->d_rms_app];
        m4Buf(m, g_gd.x32, 0, 0); m4Buf(m, L->in_ln, 0, 1); m4Buf(m, g_gd.part_ss, 0, 2); m4Buf(m, g_gd.n16, 0, 3);
        [m->e dispatchThreadgroups:MTLSizeMake(20, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);
    } else {
        float msc = 0.7f;
        [m->e setComputePipelineState:Pd->d_rms];
        m4Buf(m, g_gd.x32, 0, 0); m4Buf(m, L->in_ln, 0, 1); m4Buf(m, g_gd.n16, 0, 2); m4Bytes(m, &msc, 4, 3);
        [m->e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);
    }
    m4DI8(m, Pd, &L->akp, g_gd.n16, g_gd.dyn32);
    m4Bar(m);
    [m->e setComputePipelineState:Pd->d_gc0];
    m4Buf(m, g_gd.n16, 0, 0); m4Buf(m, g_gd.dyn32, 0, 1); m4Buf(m, L->abase, 0, 2); m4Buf(m, g_gd.g0_16, 0, 3);
    [m->e dispatchThreadgroups:MTLSizeMake(20, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    m4DLut4(m, Pd, &L->q, g_gd.g0_16, g_gd.q32, g_gd.dummy, 0u);
    m4DLut4(m, Pd, &L->k, g_gd.g0_16, g_gd.k32, g_gd.dummy, 0u);
    m4DLut4(m, Pd, &L->v, g_gd.g0_16, g_gd.v32, g_gd.dummy, 0u);
    m4Bar(m);
    [m->e setComputePipelineState:Pd->d_qkv];
    m4Buf(m, g_gd.q32, 0, 0); m4Buf(m, g_gd.k32, 0, 1); m4Buf(m, g_gd.v32, 0, 2);
    m4Buf(m, L->qn, 0, 3); m4Buf(m, L->kn, 0, 4); m4Buf(m, g_gd.qcs, 0, 5);
    m4Buf(m, g_gd.Q16, 0, 6); m4Buf(m, L->ring_K, 0, 7); m4Buf(m, L->ring_V, 0, 8);
    [m->e dispatchThreadgroups:MTLSizeMake(24, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    m4Bar(m);
    [m->e setComputePipelineState:Pd->d_attn];
    m4Buf(m, g_gd.Q16, 0, 0); m4Buf(m, L->ring_K, 0, 1); m4Buf(m, L->ring_V, 0, 2);
    m4Buf(m, g_gd.vis, 0, 3); m4Buf(m, g_gd.OP, 0, 4); m4Buf(m, g_gd.MP, 0, 5); m4Buf(m, g_gd.LP, 0, 6);
    m4Bytes(m, dap, sizeof(*dap), 7); m4Buf(m, g_gd.attn_out16, 0, 8);
    [m->e dispatchThreadgroups:MTLSizeMake(dap->nc, 2, 4) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    m4Bar(m);
    if (dap->nc > 1u) {
        [m->e setComputePipelineState:Pd->d_amg];
        m4Buf(m, g_gd.OP, 0, 0); m4Buf(m, g_gd.MP, 0, 1); m4Buf(m, g_gd.LP, 0, 2);
        m4Buf(m, g_gd.attn_out16, 0, 3); m4Bytes(m, &dap->nc, 4, 4);
        [m->e dispatchThreadgroups:MTLSizeMake(16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        m4Bar(m);
    }
    m4DLut4(m, Pd, &L->o, g_gd.attn_out16, g_gd.dummy, mix_send, 1u);
}

static API_AVAILABLE(macos(26.0)) void encodeDraftFfnM4(M4Enc *m, PipeT *Pd, int l, id<MTLBuffer> mix_send) {
    DLayer *L = &g_gd.L[l];
    [m->e setComputePipelineState:Pd->d_gc1_ss];
    m4Buf(m, g_gd.x32, 0, 0); m4Buf(m, g_gd.y16, 0, 1); m4Buf(m, g_gd.dyn32, 0, 2);
    m4Buf(m, L->abase, 0, 3); m4Buf(m, g_gd.part_ss, 0, 4);
    [m->e dispatchThreadgroups:MTLSizeMake(20, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    [m->e setComputePipelineState:Pd->d_rms_app];
    m4Buf(m, g_gd.x32, 0, 0); m4Buf(m, L->post_ln, 0, 1); m4Buf(m, g_gd.part_ss, 0, 2); m4Buf(m, g_gd.n16, 0, 3);
    [m->e dispatchThreadgroups:MTLSizeMake(20, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    m4DI8(m, Pd, &L->mkp, g_gd.n16, g_gd.dyn32);
    m4Bar(m);
    [m->e setComputePipelineState:Pd->d_gc0];
    m4Buf(m, g_gd.n16, 0, 0); m4Buf(m, g_gd.dyn32, 0, 1); m4Buf(m, L->mbase, 0, 2); m4Buf(m, g_gd.g0_16, 0, 3);
    [m->e dispatchThreadgroups:MTLSizeMake(20, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    m4DLut4(m, Pd, &L->gate, g_gd.g0_16, g_gd.ffn_g32, g_gd.dummy, 0u);
    m4DLut4(m, Pd, &L->up,   g_gd.g0_16, g_gd.ffn_u32, g_gd.dummy, 0u);
    m4Bar(m);
    uint32_t fn4 = (g_gd.F_mlp * 8u) >> 2;
    [m->e setComputePipelineState:Pd->d_sw];
    m4Buf(m, g_gd.ffn_g32, 0, 0); m4Buf(m, g_gd.ffn_u32, 0, 1); m4Buf(m, g_gd.ffn_a16, 0, 2); m4Bytes(m, &fn4, 4, 3);
    [m->e dispatchThreadgroups:MTLSizeMake((fn4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    m4DLut4(m, Pd, &L->down, g_gd.ffn_a16, g_gd.dummy, mix_send, 1u);
}

static API_AVAILABLE(macos(26.0)) void encodeDraftFinalM4(M4Enc *m, PipeT *Pd, int do_hp) {
    [m->e setComputePipelineState:Pd->d_gc1];
    m4Buf(m, g_gd.x32, 0, 0); m4Buf(m, g_gd.y16, 0, 1); m4Buf(m, g_gd.dyn32, 0, 2); m4Buf(m, g_gd.L[4].mbase, 0, 3);
    [m->e dispatchThreadgroups:MTLSizeMake(20, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    [m->e setComputePipelineState:Pd->d_fin];
    m4Buf(m, g_gd.x32, 0, 0); m4Buf(m, g_gd.final_norm, 0, 1); m4Buf(m, g_gd.head_nw, 0, 2);
    m4Buf(m, g_gd.x_norm16, 0, 3); m4Buf(m, g_gd.hx16, 0, 4); m4Buf(m, g_gd.r_out, 0, 5);
    [m->e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (do_hp) {
        m4Bar(m);
        [m->e setComputePipelineState:Pd->d_hp];
        m4Buf(m, g_gd.sel_hp, 0, 0); m4Buf(m, g_gd.x_norm16, 0, 1); m4Buf(m, g_gd.hp_out, 0, 2);
        [m->e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void runDraftStep(id<MTLCommandQueue> q, PipeT *P, PipeT *P8, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                         id<MTLBuffer> mix_send, Tp2CtrlShm *ctrl, const Tp2Req *req, Tp2Resp *resp) {
    if (@available(macOS 26.0, *)) {
        kaTouch();
        double t0 = now_us();
        PipeT *Pd = P8 ? P8 : P;
        int do_commit   = (req->flags & TP2_DFLAG_COMMIT) != 0u;
        int do_xfer     = (req->flags & TP2_DFLAG_XFER_TAPS) != 0u;
        int ingest_only = (req->flags & TP2_DFLAG_INGEST_ONLY) != 0u;
        int n_rows      = (int)req->count;
        if (n_rows < 0) n_rows = 0;
        if (n_rows > 16) n_rows = 16;
        int top_k = (int)((req->flags >> TP2_DFLAG_TOPK_SHIFT) & TP2_DFLAG_TOPK_MASK);
        if (top_k < 1) top_k = 16;
        if (top_k > 32) top_k = 32;
        const uint32_t msgBytes = (uint32_t)(TP2_HID * 8 * 2); // 81,920 B

        // 1. Optional anchor embedding lookup (zero RDMA when emb_fp16 is loaded on both ranks!)
        _Float16 anc_buf[5120];
        const _Float16 *anc_ptr = NULL;
        if (!ingest_only) {
            int32_t anc_id = req->depth[0];
            if (anc_id >= 0 && (uint32_t)anc_id < TP2_VOCAB && R->emb_fp16 != NULL) {
                anc_ptr = (const _Float16 *)(R->emb_fp16 + (size_t)anc_id * TP2_HID);
            } else {
                if (R->rank == 0) {
                    memcpy(shm->send_buf, ctrl->emb, 5120u * 2u);
                    uint64_t sa = shmStartExchange(shm, seq, msgBytes);
                    memcpy(anc_buf, ctrl->emb, 5120u * 2u);
                    shmWaitExchange(shm, sa);
                    shmRelease(shm, sa);
                } else {
                    uint32_t sl = shmExchange(shm, seq, msgBytes);
                    memcpy(anc_buf, shm->recv_buf[sl], 5120u * 2u);
                    shmRelease(shm, *seq);
                }
                anc_ptr = anc_buf;
            }
        }

        // Check if head_T8/T16 already precomputed fc + 5L K/V for the active slot's verified rows!
        waitPreKvCPU(Pd);
        int use_pre_kv = 0;
        uint32_t pre_base_off = 0u;
        uint32_t pre_max_idx = 0u;
        if (!do_xfer && n_rows > 0 && g_gd.pre_kv_valid > 0) {
            if (g_gd.pre_kv_slot[0] == g_active_slot && g_gd.pre_kv_slot[1] == g_active_slot) {
                use_pre_kv = 1; pre_base_off = 0u; pre_max_idx = 16u;
                g_gd.pre_kv_slot[0] = -1; g_gd.pre_kv_slot[1] = -1;
            } else {
                for (int ch = 0; ch < 4; ch++) {
                    if (g_gd.pre_kv_slot[ch] == g_active_slot) {
                        use_pre_kv = 1; pre_base_off = (uint32_t)(ch * 8); pre_max_idx = 8u;
                        g_gd.pre_kv_slot[ch] = -1;
                        break;
                    }
                }
            }
            if (use_pre_kv) {
                for (int j = 0; j < n_rows; j++) {
                    if (req->commit_path[j] >= pre_max_idx) { use_pre_kv = 0; break; }
                }
            }
            int any_pkv2 = 0;
            for (int k = 0; k < 4; k++) if (g_gd.pre_kv_slot[k] >= 0) any_pkv2 = 1;
            if (!any_pkv2) g_gd.pre_kv_valid = 0;
        }

        int64_t ctx_pos[16] = {0};
        uint32_t slots[16]  = {0};
        uint32_t src_idx[16] = {0};
        int fc_launched = 0;
        uint64_t ev_fc = 0;
        int tap_off = 0, n_tap_cur = n_rows;

        if (use_pre_kv) {
            for (int j = 0; j < n_rows; j++) {
                src_idx[j] = pre_base_off + req->commit_path[j];
                ctx_pos[j] = (int64_t)req->layer + (int64_t)j;
                slots[j]   = (uint32_t)(ctx_pos[j] % 2048);
                g_gd.slot_pos[slots[j]] = ctx_pos[j];
            }
            fillDraftRope((float *)g_gd.ccs.contents, ctx_pos, n_rows);
            n_tap_cur = n_rows;
        } else {
            // 2a. If EXTEND16 accepted 9..16 rows (commit_path), ingest first (n_rows - 8) rows into ring_K/V first!
            if (!do_xfer && n_rows > 8) {
                int n_ex = n_rows - 8;
                const uint16_t *ex_src[8];
                int64_t ex_pos[8] = {0};
                uint32_t ex_slots[8] = {0};
                for (int j = 0; j < n_ex; j++) {
                    uint32_t idx = req->commit_path[j];
                    if (idx >= TP2_MAX_T) idx = 0;
                    ex_src[j] = g_gd.last_taps_rank + (size_t)idx * 12800u;
                    ex_pos[j] = (int64_t)req->layer + (int64_t)j;
                    ex_slots[j] = (uint32_t)(ex_pos[j] % 2048);
                }
                uint16_t *fdst = (uint16_t *)g_gd.feat16.contents;
                const uint16_t *const *esrc_p = ex_src;
                dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
                dispatch_apply(4, par_q, ^(size_t sl) {
                    size_t c0 = sl * 3200u, c1 = c0 + 3200u;
                    for (size_t c = c0; c < c1; c++) {
                        uint16_t *d = fdst + c * 8u;
                        for (int j = 0; j < n_ex; j++) d[j] = esrc_p[j][c];
                        for (int j = n_ex; j < 8; j++) d[j] = 0u;
                    }
                });
                fillDraftRope((float *)g_gd.ccs.contents, ex_pos, n_ex);
                [g_m4.alloc[0] reset];
                [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
                {
                    id<MTL4ComputeCommandEncoder> e = [g_m4.cb[0] computeCommandEncoder];
                    [e setArgumentTable:g_m4.at[0]];
                    M4Enc m = {e, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
                    m4DLut4(&m, Pd, &g_gd.fc, g_gd.feat16, g_gd.dummy, mix_send, 1u);
                    [e endEncoding];
                }
                [g_m4.cb[0] endCommandBuffer];
                uint64_t ev_ex = ++Pd->spin_val;
                id<MTL4CommandBuffer> cbex = g_m4.cb[0];
                [g_m4.q4 commit:&cbex count:1];
                [g_m4.q4 signalEvent:Pd->spin_ev value:ev_ex];
                while (Pd->spin_ev.signaledValue < ev_ex) {}
                uint32_t slex = shmExchange(shm, seq, msgBytes);
                add2F16ToF32Scale16((const _Float16 *)shm->send_buf, (const _Float16 *)shm->recv_buf[slex],
                                    (float *)g_gd.fused32.contents, TP2_HID * 8u);
                shmRelease(shm, *seq);
                [g_m4.alloc[1] reset];
                [g_m4.cb[1] beginCommandBufferWithAllocator:g_m4.alloc[1]];
                {
                    id<MTL4ComputeCommandEncoder> e = [g_m4.cb[1] computeCommandEncoder];
                    [e setArgumentTable:g_m4.at[1]];
                    M4Enc m = {e, g_m4.at[1], (uint8_t *)g_m4.cbuf[1].contents, g_m4.cbuf[1].gpuAddress, 0u};
                    encodeDraftCtxKvM4(&m, Pd, n_ex, ex_slots);
                    [e endEncoding];
                }
                [g_m4.cb[1] endCommandBuffer];
                uint64_t ev_ekv = ++Pd->spin_val;
                id<MTL4CommandBuffer> cbekv = g_m4.cb[1];
                [g_m4.q4 commit:&cbekv count:1];
                [g_m4.q4 signalEvent:Pd->spin_ev value:ev_ekv];
                while (Pd->spin_ev.signaledValue < ev_ekv) {}
                for (int j = 0; j < n_ex; j++) g_gd.slot_pos[ex_slots[j]] = ex_pos[j];
                tap_off = n_ex;
                n_tap_cur = 8;
            }
            if (do_xfer && n_tap_cur > 8) n_tap_cur = 8;

            // 2. Gather context taps (0..8 rows) into g_gd.feat16 [12800, 8] + launch FC on Metal 4!
            if (n_tap_cur > 0) {
                const uint16_t *row_src[8];
                if (do_xfer) {
                    uint32_t xfer_b = (uint32_t)((size_t)n_tap_cur * 12800u * 2u);
                    if (R->rank == 0) {
                        shmSendBulk(shm, seq, ctrl->xfer + xfer_b, xfer_b);
                        for (int j = 0; j < n_tap_cur; j++) row_src[j] = (const uint16_t *)ctrl->xfer + (size_t)j * 12800u;
                    } else {
                        shmRecvBulk(shm, seq, shm->bulk_buf, xfer_b, 0);
                        for (int j = 0; j < n_tap_cur; j++) row_src[j] = (const uint16_t *)shm->bulk_buf + (size_t)j * 12800u;
                    }
                    for (int j = 0; j < n_tap_cur; j++) ctx_pos[j] = (int64_t)req->parent[j];
                } else {
                    for (int j = 0; j < n_tap_cur; j++) {
                        uint32_t idx = req->commit_path[tap_off + j];
                        if (idx >= TP2_MAX_T) idx = 0;
                        row_src[j] = g_gd.last_taps_rank + (size_t)idx * 12800u;
                        ctx_pos[j] = (int64_t)req->layer + (int64_t)(tap_off + j);
                    }
                }
                for (int j = 0; j < n_tap_cur; j++) slots[j] = (uint32_t)(ctx_pos[j] % 2048);

                // Transpose n_tap_cur x 12800 -> feat16[12800, 8] (4-way GCD parallel, ~15 us!)
                uint16_t *fdst = (uint16_t *)g_gd.feat16.contents;
                const uint16_t *const *rsrc_p = row_src;
                dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
                dispatch_apply(4, par_q, ^(size_t sl) {
                    size_t c0 = sl * 3200u, c1 = c0 + 3200u;
                    for (size_t c = c0; c < c1; c++) {
                        uint16_t *d = fdst + c * 8u;
                        for (int j = 0; j < n_tap_cur; j++) d[j] = rsrc_p[j][c];
                        for (int j = n_tap_cur; j < 8; j++) d[j] = 0u;
                    }
                });
                fillDraftRope((float *)g_gd.ccs.contents, ctx_pos, n_tap_cur);

                // Launch FC into slot 0 on g_m4.q4
                [g_m4.alloc[0] reset];
                [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
                {
                    id<MTL4ComputeCommandEncoder> e = [g_m4.cb[0] computeCommandEncoder];
                    [e setArgumentTable:g_m4.at[0]];
                    M4Enc m = {e, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
                    m4DLut4(&m, Pd, &g_gd.fc, g_gd.feat16, g_gd.dummy, mix_send, 1u);
                    [e endEncoding];
                }
                [g_m4.cb[0] endCommandBuffer];
                ev_fc = ++Pd->spin_val;
                id<MTL4CommandBuffer> cbfc = g_m4.cb[0];
                [g_m4.q4 commit:&cbfc count:1];
                [g_m4.q4 signalEvent:Pd->spin_ev value:ev_fc];
                fc_launched = 1;

                // Update slot_pos now (before computing vis!)
                for (int j = 0; j < n_tap_cur; j++) g_gd.slot_pos[slots[j]] = ctx_pos[j];
            }
        }

        // Fast ingest-only path (e.g. request_end or multi-turn >8 pending taps)
        if (ingest_only) {
            flushPendingCommit(q, P, P8, R);
            id<MTLCommandBuffer> cb_cm = nil;
            double tc0 = now_us();
            if (do_commit && n_rows > 0) {
                int T_cm = (R->last_T > 0) ? R->last_T : R->T;
                PipeT *P_cm = (T_cm == 8 && P8) ? P8 : P;
                TreeGDNPrm tp_cm; AttnPrm ap_cm;
                int32_t dummy_p[16] = {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
                buildTreePrm(&tp_cm, &ap_cm, dummy_p, req->commit_path, n_rows, T_cm);
                cb_cm = commitRank64Async(q, P_cm, R, req->layer, &tp_cm);
            }
            if (use_pre_kv) {
                [g_m4.alloc[1] reset];
                [g_m4.cb[1] beginCommandBufferWithAllocator:g_m4.alloc[1]];
                {
                    id<MTL4ComputeCommandEncoder> e = [g_m4.cb[1] computeCommandEncoder];
                    [e setArgumentTable:g_m4.at[1]];
                    M4Enc m = {e, g_m4.at[1], (uint8_t *)g_m4.cbuf[1].contents, g_m4.cbuf[1].gpuAddress, 0u};
                    encodeDraftCtxKvIdxM4(&m, Pd, n_tap_cur, slots, src_idx);
                    [e endEncoding];
                }
                [g_m4.cb[1] endCommandBuffer];
                uint64_t ev_kv = ++Pd->spin_val;
                id<MTL4CommandBuffer> cbkv = g_m4.cb[1];
                [g_m4.q4 commit:&cbkv count:1];
                [g_m4.q4 signalEvent:Pd->spin_ev value:ev_kv];
                while (Pd->spin_ev.signaledValue < ev_kv) {}
            } else if (fc_launched) {
                while (Pd->spin_ev.signaledValue < ev_fc) {}
                uint32_t sl = shmExchange(shm, seq, msgBytes);
                add2F16ToF32Scale16((const _Float16 *)shm->send_buf, (const _Float16 *)shm->recv_buf[sl],
                                    (float *)g_gd.fused32.contents, TP2_HID * 8u);
                shmRelease(shm, *seq);
                [g_m4.alloc[1] reset];
                [g_m4.cb[1] beginCommandBufferWithAllocator:g_m4.alloc[1]];
                {
                    id<MTL4ComputeCommandEncoder> e = [g_m4.cb[1] computeCommandEncoder];
                    [e setArgumentTable:g_m4.at[1]];
                    M4Enc m = {e, g_m4.at[1], (uint8_t *)g_m4.cbuf[1].contents, g_m4.cbuf[1].gpuAddress, 0u};
                    encodeDraftCtxKvM4(&m, Pd, n_tap_cur, slots);
                    [e endEncoding];
                }
                [g_m4.cb[1] endCommandBuffer];
                uint64_t ev_kv = ++Pd->spin_val;
                id<MTL4CommandBuffer> cbkv = g_m4.cb[1];
                [g_m4.q4 commit:&cbkv count:1];
                [g_m4.q4 signalEvent:Pd->spin_ev value:ev_kv];
                while (Pd->spin_ev.signaledValue < ev_kv) {}
            }
            if (cb_cm) [cb_cm waitUntilCompleted];
            uint32_t ack = 0xA5A50001u;
            if (R->rank == 0) shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
            else              shmSendBulk(shm, seq, &ack, sizeof ack);
            if (resp) {
                resp->status = 0;
                resp->ms_commit = do_commit ? (float)((now_us() - tc0) / 1e3) : 0.0f;
                resp->ms_total  = (float)((now_us() - t0) / 1e3);
            }
            return;
        }

        // 3. While FC runs on GPU, fill x32 (anchor + 7 mask_emb) with NEON, qcs, vis, and dap!
        {
            float *x32 = (float *)g_gd.x32.contents;
            const float16_t *ap = (const float16_t *)anc_ptr;
            const float16_t *me = (const float16_t *)g_gd.mask_emb.contents;
            for (int c = 0; c < 5120; c += 4) {
                float32x4_t av = vcvt_f32_f16(vld1_f16(ap + c));
                float32x4_t mv = vcvt_f32_f16(vld1_f16(me + c));
                float a_arr[4], m_arr[4];
                vst1q_f32(a_arr, av); vst1q_f32(m_arr, mv);
                for (int k = 0; k < 4; k++) {
                    float *r = x32 + (size_t)(c + k) * 8u;
                    float32x4_t vm = vdupq_n_f32(m_arr[k]);
                    vst1q_f32(r, vsetq_lane_f32(a_arr[k], vm, 0));
                    vst1q_f32(r + 4, vm);
                }
            }
        }
        int64_t qpos[8];
        for (int t = 0; t < 8; t++) qpos[t] = (int64_t)req->p0 + (int64_t)t;
        fillDraftRope((float *)g_gd.qcs.contents, qpos, 8);

        int max_w = -1;
        uint8_t *vis = (uint8_t *)g_gd.vis.contents;
        for (int w = 0; w < 2048; w++) {
            int64_t sp = g_gd.slot_pos[w];
            if (sp >= 0) max_w = w;
        }
        uint32_t max_slot = (max_w < 0) ? 0u : (((uint32_t)(max_w + 1) + 127u) & ~127u);
        if (max_slot > 2048u) max_slot = 2048u;
        DraftAttnPrm dap;
        dap.max_slot = max_slot;
        dap.ck = 512u;
        dap.nc = (max_slot == 0u) ? 1u : ((max_slot + 511u) / 512u);
        dap.pad = 0u;
        if (max_slot > 0u) {
            for (int t = 0; t < 8; t++) {
                int64_t qp = qpos[t];
                uint8_t *vr = vis + (size_t)t * 2048u;
                for (uint32_t w = 0; w < max_slot; w++) {
                    int64_t sp = g_gd.slot_pos[w];
                    vr[w] = (sp >= 0 && llabs(qp - sp) < 2048) ? 1u : 0u;
                }
            }
        }

        // Pre-encode L0 Attn (with fused ctx_kv if n_rows > 0!) into slot 1 while FC runs in slot 0!
        int cur_slot = fc_launched ? 1 : 0;
        int ctx_mode = use_pre_kv ? 2 : (fc_launched ? 1 : 0);
        [g_m4.alloc[cur_slot] reset];
        [g_m4.cb[cur_slot] beginCommandBufferWithAllocator:g_m4.alloc[cur_slot]];
        {
            id<MTL4ComputeCommandEncoder> e = [g_m4.cb[cur_slot] computeCommandEncoder];
            [e setArgumentTable:g_m4.at[cur_slot]];
            M4Enc m = {e, g_m4.at[cur_slot], (uint8_t *)g_m4.cbuf[cur_slot].contents, g_m4.cbuf[cur_slot].gpuAddress, 0u};
            encodeDraftAttnM4(&m, Pd, 0, ctx_mode, n_tap_cur, slots, src_idx, &dap, mix_send);
            [e endEncoding];
        }
        [g_m4.cb[cur_slot] endCommandBuffer];

        if (fc_launched) {
            while (Pd->spin_ev.signaledValue < ev_fc) {}
            uint32_t sl = shmExchange(shm, seq, msgBytes);
            add2F16ToF32Scale16((const _Float16 *)shm->send_buf, (const _Float16 *)shm->recv_buf[sl],
                                (float *)g_gd.fused32.contents, TP2_HID * 8u);
            shmRelease(shm, *seq);
        }

        // 4. Execute 5 layers on Metal 4 (alternating slots 0/1 to hide 100% of CPU CB encoding behind GPU!)
        for (int l = 0; l < 5; l++) {
            // Submit Attn CB (in cur_slot)
            uint64_t ev_a = ++Pd->spin_val;
            id<MTL4CommandBuffer> cba = g_m4.cb[cur_slot];
            [g_m4.q4 commit:&cba count:1];
            [g_m4.q4 signalEvent:Pd->spin_ev value:ev_a];

            // Pre-encode FFN CB for layer l into nxt_slot while GPU runs Attn!
            int nxt_slot = cur_slot ^ 1;
            [g_m4.alloc[nxt_slot] reset];
            [g_m4.cb[nxt_slot] beginCommandBufferWithAllocator:g_m4.alloc[nxt_slot]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[nxt_slot] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[nxt_slot]];
                M4Enc m = {e, g_m4.at[nxt_slot], (uint8_t *)g_m4.cbuf[nxt_slot].contents, g_m4.cbuf[nxt_slot].gpuAddress, 0u};
                encodeDraftFfnM4(&m, Pd, l, mix_send);
                [e endEncoding];
            }
            [g_m4.cb[nxt_slot] endCommandBuffer];

            while (Pd->spin_ev.signaledValue < ev_a) {}
            uint32_t sla = shmExchange(shm, seq, msgBytes);
            add2F16((const _Float16 *)shm->send_buf, (const _Float16 *)shm->recv_buf[sla],
                    (_Float16 *)g_gd.y16.contents, TP2_HID * 8u);
            shmRelease(shm, *seq);

            // Submit FFN CB (in nxt_slot)
            cur_slot = nxt_slot;
            uint64_t ev_f = ++Pd->spin_val;
            id<MTL4CommandBuffer> cbf = g_m4.cb[cur_slot];
            [g_m4.q4 commit:&cbf count:1];
            [g_m4.q4 signalEvent:Pd->spin_ev value:ev_f];

            // Pre-encode next layer's Attn CB (or Final CB after L4) into nxt_slot2!
            int nxt_slot2 = cur_slot ^ 1;
            [g_m4.alloc[nxt_slot2] reset];
            [g_m4.cb[nxt_slot2] beginCommandBufferWithAllocator:g_m4.alloc[nxt_slot2]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[nxt_slot2] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[nxt_slot2]];
                M4Enc m = {e, g_m4.at[nxt_slot2], (uint8_t *)g_m4.cbuf[nxt_slot2].contents, g_m4.cbuf[nxt_slot2].gpuAddress, 0u};
                if (l + 1 < 5) encodeDraftAttnM4(&m, Pd, l + 1, 0, 0, slots, src_idx, &dap, mix_send);
                else           encodeDraftFinalM4(&m, Pd, 0);
                [e endEncoding];
            }
            [g_m4.cb[nxt_slot2] endCommandBuffer];

            while (Pd->spin_ev.signaledValue < ev_f) {}
            uint32_t slf = shmExchange(shm, seq, msgBytes);
            add2F16((const _Float16 *)shm->send_buf, (const _Float16 *)shm->recv_buf[slf],
                    (_Float16 *)g_gd.y16.contents, TP2_HID * 8u);
            shmRelease(shm, *seq);
            cur_slot = nxt_slot2;
        }

        // 5. Submit Final CB (d_gc1(L4) + d_fin); pre-encode R0 d_hp (hp_slot, 0.15 ms) and Metal 4 commitRank64
        //    (dedicated slot 2, non-blocking!) so BOTH overlap with 2-ANE head_T8 + Python build_tree + next verify IPC!
        uint64_t ev_fin = ++Pd->spin_val;
        id<MTL4CommandBuffer> cbfin = g_m4.cb[cur_slot];
        [g_m4.q4 commit:&cbfin count:1];
        [g_m4.q4 signalEvent:Pd->spin_ev value:ev_fin];

        int hp_slot = cur_slot ^ 1;
        if (R->rank == 0) {
            [g_m4.alloc[hp_slot] reset];
            [g_m4.cb[hp_slot] beginCommandBufferWithAllocator:g_m4.alloc[hp_slot]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[hp_slot] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[hp_slot]];
                M4Enc m = {e, g_m4.at[hp_slot], (uint8_t *)g_m4.cbuf[hp_slot].contents, g_m4.cbuf[hp_slot].gpuAddress, 0u};
                [m.e setComputePipelineState:Pd->d_hp];
                m4Buf(&m, g_gd.sel_hp, 0, 0); m4Buf(&m, g_gd.x_norm16, 0, 1); m4Buf(&m, g_gd.hp_out, 0, 2);
                [m.e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            [g_m4.cb[hp_slot] endCommandBuffer];
        }

        int has_bg_cm = (do_commit && n_rows > 0);
        if (has_bg_cm) {
            flushPendingCommit(q, P, P8, R);
            [g_m4.alloc[2] reset];
            [g_m4.cb[2] beginCommandBufferWithAllocator:g_m4.alloc[2]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[2] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[2]];
                M4Enc m = {e, g_m4.at[2], (uint8_t *)g_m4.cbuf[2].contents, g_m4.cbuf[2].gpuAddress, 0u};
                int T_cm = (R->last_T > 0) ? R->last_T : R->T;
                PipeT *P_cm = (T_cm == 8 && P8) ? P8 : P;
                TreeGDNPrm tp_cm; AttnPrm ap_cm;
                int32_t dummy_p[16] = {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
                buildTreePrm(&tp_cm, &ap_cm, dummy_p, req->commit_path, n_rows, T_cm);
                uint32_t p0_cm = req->layer, lm_cm = R->Lmax;
                // Copy shared constants ONCE into cbuf and reuse GPU addresses across all 64 layers (~400 B total!)
                uint32_t o_tp = (m.coff + 15u) & ~15u; memcpy(m.cp + o_tp, &tp_cm, sizeof(tp_cm)); m.coff = o_tp + (uint32_t)sizeof(tp_cm);
                uint32_t o_p0 = (m.coff + 15u) & ~15u; memcpy(m.cp + o_p0, &p0_cm, 4); m.coff = o_p0 + 4u;
                uint32_t o_lm = (m.coff + 15u) & ~15u; memcpy(m.cp + o_lm, &lm_cm, 4); m.coff = o_lm + 4u;
                uint64_t gpu_tp = m.cgpu + (uint64_t)o_tp, gpu_p0 = m.cgpu + (uint64_t)o_p0, gpu_lm = m.cgpu + (uint64_t)o_lm;
                for (int i = 0; i < R->n_layers; i++) {
                    LayerGPU *L = &R->L[i];
                    if (!L->is_attn) {
                        [m.e setComputePipelineState:P_cm->g_conv_c];
                        m4Buf(&m, L->pend_qkv, 0, 0); m4Buf(&m, L->CS, 0, 1);
                        [m.at setAddress:gpu_tp atIndex:2];
                        [m.e dispatchThreadgroups:MTLSizeMake((5120u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [m.e setComputePipelineState:P_cm->g_rec_c];
                        m4Buf(&m, L->pend_kh, 0, 0); m4Buf(&m, L->pend_dec, 0, 1);
                        m4Buf(&m, L->pend_U, 0, 2); m4Buf(&m, L->S, 0, 3);
                        [m.at setAddress:gpu_tp atIndex:4];
                        [m.e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [m.e setComputePipelineState:P_cm->a_comp];
                        m4Buf(&m, L->K8, 0, 0); m4Buf(&m, L->KS, 0, 1);
                        m4Buf(&m, L->V8, 0, 2); m4Buf(&m, L->VS, 0, 3);
                        [m.at setAddress:gpu_tp atIndex:4];
                        [m.at setAddress:gpu_p0 atIndex:5];
                        [m.at setAddress:gpu_lm atIndex:6];
                        m4Buf(&m, L->Vf, 0, 7);
                        [m.e dispatchThreadgroups:MTLSizeMake(256, 2, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    }
                }
                [e endEncoding];
            }
            [g_m4.cb[2] endCommandBuffer];
        }
        while (Pd->spin_ev.signaledValue < ev_fin) {}
        double t_gpu = now_us();

        // Launch R0 d_hp (0.15 ms) + Metal 4 commit (non-blocking, GPU-synced via waitForEvent in runVerify64!)
        uint64_t ev_hp = 0;
        if (R->rank == 0) {
            ev_hp = ++Pd->spin_val;
            id<MTL4CommandBuffer> cbhp = g_m4.cb[hp_slot];
            [g_m4.q4 commit:&cbhp count:1];
            [g_m4.q4 signalEvent:Pd->spin_ev value:ev_hp];
        }
        if (has_bg_cm) {
            uint64_t ev_cm = ++Pd->spin_val;
            id<MTL4CommandBuffer> cbcm = g_m4.cb[2];
            [g_m4.q4 commit:&cbcm count:1];
            [g_m4.q4 signalEvent:Pd->spin_ev value:ev_cm];
            g_m4.cm_ev_obj = Pd->spin_ev;
            g_m4.cm_ev_val = ev_cm;
            g_m4.cm_need_gpu_wait = 1;
        }

        // 7. Direct 2-ANE head_T8 on BOTH ranks + NEON top-K + RDMA merge!
        void *hx_buf  = R->has_dyn_t8 ? R->head_x8    : R->head_x;
        void *hy_buf  = R->has_dyn_t8 ? R->head_y8    : R->head_y;
        void *h_bind  = R->has_dyn_t8 ? R->head_bind8 : R->head_bind;
        int64_t hx_st = R->has_dyn_t8 ? R->head_xst8  : R->head_xst;
        int64_t hy_st = R->has_dyn_t8 ? R->head_yst8  : R->head_yst;
        packToANE((const _Float16 *)g_gd.hx16.contents, (_Float16 *)CAI.buf_addr(hx_buf), hx_st, 8);
        char err[2048] = {0};
        if (CAI.run(1, &h_bind, NULL, err, sizeof err) != 0) die("ANE draft_step head: %s", err);

        BestTok *loc_tk = (BestTok *)shm->send_buf;
        localHeadTopKBuf((const _Float16 *)CAI.buf_addr(hy_buf), hy_st, R->rank, 7, top_k, loc_tk);
        uint32_t slh = shmExchange(shm, seq, msgBytes);
        if (ev_hp) { while (Pd->spin_ev.signaledValue < ev_hp) {} }
        if (R->rank == 0 && ctrl) {
            const BestTok *peer_tk = (const BestTok *)shm->recv_buf[slh];
            size_t ids_b = (size_t)7 * (size_t)top_k * sizeof(uint32_t);
            uint32_t *out_ids  = (uint32_t *)ctrl->xfer;
            float    *out_vals = (float *)(ctrl->xfer + ids_b);
            for (int d = 0; d < 7; d++) {
                BestTok dummy_best;
                mergeTopKRow(loc_tk + (size_t)d * top_k, peer_tk + (size_t)d * top_k,
                             top_k, out_ids + (size_t)d * top_k, out_vals + (size_t)d * top_k, &dummy_best);
            }
            memcpy(ctrl->xfer + 2u * ids_b, g_gd.r_out.contents, 8u * sizeof(float));
            memcpy(ctrl->xfer + 2u * ids_b + 8u * sizeof(float), g_gd.hp_out.contents, 7u * 256u * 2u);
        }
        shmRelease(shm, *seq);
        double t_end = now_us();

        if (resp) {
            resp->status    = 0;
            resp->T         = 7u;
            resp->Lmax      = R->Lmax;
            resp->ms_layers = (float)((t_gpu - t0) / 1e3);
            resp->ms_head   = (float)((t_end - t_gpu) / 1e3);
            resp->ms_commit = 0.0f;
            resp->ms_total  = (float)((t_end - t0) / 1e3);
        }
    }
}

// ---- Batched B=2..4 TP2 Metal 4 GPU DFlash2 Drafter (T=16 for B=2, T=32 for B=3..4) + Fused Commit + Packed head_T16! ----
static API_AVAILABLE(macos(26.0)) void encodeDraftBatchAttnM4(
    M4Enc *m, PipeT *Pd, PipeT *P8, int l, int B, Tp2Slot *const S[4],
    const int use_pre_kv[4], const int n_rows[4], const uint32_t c_slots[4][16], const uint32_t c_src[4][16],
    const DraftAttnPrm dap[4], id<MTLBuffer> draft_send)
{
    DLayer *L = &g_gd.L[l];
    if (l == 0) {
        int any_ckv = 0;
        for (int b = 0; b < B; b++) {
            if (!use_pre_kv[b] || n_rows[b] <= 0) continue;
            any_ckv = 1;
            const NSUInteger kv_stride = 512u * 8u * 4u;
            for (int ll = 0; ll < 5; ll++) {
                [m->e setComputePipelineState:P8->d_ckv_idx];
                m4Buf(m, g_gd.pre_k32, (NSUInteger)ll * kv_stride, 0);
                m4Buf(m, g_gd.pre_v32, (NSUInteger)ll * kv_stride, 1);
                m4Buf(m, g_gd.L[ll].kn, 0, 2);
                m4Buf(m, g_gd.bccs[b], 0, 3);
                m4Bytes(m, c_slots[b], 64, 4);
                m4Buf(m, S[b]->d_ring_K[ll], 0, 5);
                m4Buf(m, S[b]->d_ring_V[ll], 0, 6);
                m4Bytes(m, c_src[b], 64, 7);
                [m->e dispatchThreadgroups:MTLSizeMake(4, (NSUInteger)n_rows[b], 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        if (any_ckv) m4Bar(m);
    }
    if (l > 0) {
        [m->e setComputePipelineState:Pd->d_gc1_ss];
        m4Buf(m, g_gd.bx32, 0, 0); m4Buf(m, g_gd.by16, 0, 1); m4Buf(m, g_gd.bdyn32, 0, 2);
        m4Buf(m, g_gd.L[l - 1].mbase, 0, 3); m4Buf(m, g_gd.bpart_ss, 0, 4);
        [m->e dispatchThreadgroups:MTLSizeMake(20, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);
        [m->e setComputePipelineState:Pd->d_rms_app];
        m4Buf(m, g_gd.bx32, 0, 0); m4Buf(m, L->in_ln, 0, 1); m4Buf(m, g_gd.bpart_ss, 0, 2); m4Buf(m, g_gd.bn16, 0, 3);
        [m->e dispatchThreadgroups:MTLSizeMake(20, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);
    } else {
        float msc = 0.7f;
        [m->e setComputePipelineState:Pd->d_rms];
        m4Buf(m, g_gd.bx32, 0, 0); m4Buf(m, L->in_ln, 0, 1); m4Buf(m, g_gd.bn16, 0, 2); m4Bytes(m, &msc, 4, 3);
        [m->e dispatchThreadgroups:MTLSizeMake(8, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4Bar(m);
    }
    m4DI8(m, Pd, &L->akp, g_gd.bn16, g_gd.bdyn32);
    m4Bar(m);
    [m->e setComputePipelineState:Pd->d_gc0];
    m4Buf(m, g_gd.bn16, 0, 0); m4Buf(m, g_gd.bdyn32, 0, 1); m4Buf(m, L->abase, 0, 2); m4Buf(m, g_gd.bg0_16, 0, 3);
    [m->e dispatchThreadgroups:MTLSizeMake(20, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    // Weight-bound Q/K/V projections ONCE across all B slots!
    m4DLut4(m, Pd, &L->q, g_gd.bg0_16, g_gd.bq32, g_gd.dummy, 0u);
    m4DLut4(m, Pd, &L->k, g_gd.bg0_16, g_gd.bk32, g_gd.dummy, 0u);
    m4DLut4(m, Pd, &L->v, g_gd.bg0_16, g_gd.bv32, g_gd.dummy, 0u);
    m4Bar(m);

    // Parallel B-slot QKV RoPE + sliding-window ring attention!
    [m->e setComputePipelineState:Pd->d_qkv];
    for (int b = 0; b < B; b++) {
        uint32_t t_off = (uint32_t)(b * 8);
        m4Buf(m, g_gd.bq32, 0, 0); m4Buf(m, g_gd.bk32, 0, 1); m4Buf(m, g_gd.bv32, 0, 2);
        m4Buf(m, L->qn, 0, 3); m4Buf(m, L->kn, 0, 4); m4Buf(m, g_gd.bqcs[b], 0, 5);
        m4Buf(m, g_gd.bQ16[b], 0, 6); m4Buf(m, S[b]->d_ring_K[l], 0, 7); m4Buf(m, S[b]->d_ring_V[l], 0, 8);
        m4Bytes(m, &t_off, 4, 9);
        [m->e dispatchThreadgroups:MTLSizeMake(24, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    m4Bar(m);

    int any_merge = 0;
    [m->e setComputePipelineState:Pd->d_attn];
    for (int b = 0; b < B; b++) {
        if (dap[b].nc > 1u) any_merge = 1;
        m4Buf(m, g_gd.bQ16[b], 0, 0); m4Buf(m, S[b]->d_ring_K[l], 0, 1); m4Buf(m, S[b]->d_ring_V[l], 0, 2);
        m4Buf(m, g_gd.bvis[b], 0, 3); m4Buf(m, g_gd.bOP[b], 0, 4); m4Buf(m, g_gd.bMP[b], 0, 5); m4Buf(m, g_gd.bLP[b], 0, 6);
        m4Bytes(m, &dap[b], sizeof(DraftAttnPrm), 7); m4Buf(m, g_gd.battn_out16, 0, 8);
        [m->e dispatchThreadgroups:MTLSizeMake(dap[b].nc, 2, 4) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    m4Bar(m);
    if (any_merge) {
        [m->e setComputePipelineState:Pd->d_amg];
        for (int b = 0; b < B; b++) {
            if (dap[b].nc <= 1u) continue;
            uint32_t t_off = (uint32_t)(b * 8);
            m4Buf(m, g_gd.bOP[b], 0, 0); m4Buf(m, g_gd.bMP[b], 0, 1); m4Buf(m, g_gd.bLP[b], 0, 2);
            m4Buf(m, g_gd.battn_out16, 0, 3); m4Bytes(m, &dap[b].nc, 4, 4); m4Bytes(m, &t_off, 4, 5);
            [m->e dispatchThreadgroups:MTLSizeMake(16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        m4Bar(m);
    }
    m4DLut4(m, Pd, &L->o, g_gd.battn_out16, g_gd.dummy, draft_send, (Pd->T == 32) ? t32QWriteMode() : 1u);
}

static API_AVAILABLE(macos(26.0)) void encodeDraftBatchFfnM4(M4Enc *m, PipeT *Pd, int l, int B, id<MTLBuffer> draft_send) {
    DLayer *L = &g_gd.L[l];
    [m->e setComputePipelineState:Pd->d_gc1_ss];
    m4Buf(m, g_gd.bx32, 0, 0); m4Buf(m, g_gd.by16, 0, 1); m4Buf(m, g_gd.bdyn32, 0, 2);
    m4Buf(m, L->abase, 0, 3); m4Buf(m, g_gd.bpart_ss, 0, 4);
    [m->e dispatchThreadgroups:MTLSizeMake(20, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    [m->e setComputePipelineState:Pd->d_rms_app];
    m4Buf(m, g_gd.bx32, 0, 0); m4Buf(m, L->post_ln, 0, 1); m4Buf(m, g_gd.bpart_ss, 0, 2); m4Buf(m, g_gd.bn16, 0, 3);
    [m->e dispatchThreadgroups:MTLSizeMake(20, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    m4DI8(m, Pd, &L->mkp, g_gd.bn16, g_gd.bdyn32);
    m4Bar(m);
    [m->e setComputePipelineState:Pd->d_gc0];
    m4Buf(m, g_gd.bn16, 0, 0); m4Buf(m, g_gd.bdyn32, 0, 1); m4Buf(m, L->mbase, 0, 2); m4Buf(m, g_gd.bg0_16, 0, 3);
    [m->e dispatchThreadgroups:MTLSizeMake(20, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    m4DLut4(m, Pd, &L->gate, g_gd.bg0_16, g_gd.bffn_g32, g_gd.dummy, 0u);
    m4DLut4(m, Pd, &L->up,   g_gd.bg0_16, g_gd.bffn_u32, g_gd.dummy, 0u);
    m4Bar(m);
    uint32_t fn4 = (g_gd.F_mlp * (uint32_t)Pd->T) >> 2;
    [m->e setComputePipelineState:Pd->d_sw];
    m4Buf(m, g_gd.bffn_g32, 0, 0); m4Buf(m, g_gd.bffn_u32, 0, 1); m4Buf(m, g_gd.bffn_a16, 0, 2); m4Bytes(m, &fn4, 4, 3);
    [m->e dispatchThreadgroups:MTLSizeMake((fn4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4Bar(m);
    m4DLut4(m, Pd, &L->down, g_gd.bffn_a16, g_gd.dummy, draft_send, (Pd->T == 32) ? t32QWriteMode() : 1u);
}

static inline void packDraftPairToANE16(const _Float16 *hx_all, int idx_a, int idx_b, _Float16 *dst_ane, int64_t sc) {
    const _Float16 *pa = hx_all + (size_t)idx_a * (5120u * 8u);
    const _Float16 *pb = (idx_b >= 0) ? (hx_all + (size_t)idx_b * (5120u * 8u)) : NULL;
    dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(4, par_q, ^(size_t sl) {
        size_t c0 = sl * 1280u, c1 = c0 + 1280u;
        for (size_t c = c0; c < c1; c++) {
            _Float16 *d = dst_ane + c * (size_t)sc;
            const _Float16 *sa = pa + c * 8u;
            memcpy(d, sa, 14);
            if (pb) {
                memcpy(d + 7, pb + c * 8u, 14);
            } else {
                memset(d + 7, 0, 14);
            }
            d[14] = (_Float16)0.0f;
            d[15] = (_Float16)0.0f;
        }
    });
}

static void runDraftBatch(id<MTLCommandQueue> q, PipeT *P, PipeT *P8, PipeT *P32, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                          id<MTLBuffer> mix_send16, id<MTLBuffer> mix_send32, Tp2CtrlShm *ctrl,
                          const Tp2Req *req, const Tp2BatchDraftHdr *hdr, Tp2Resp *resp) {
    if (@available(macOS 26.0, *)) {
        kaTouch();
        double t0 = now_us();
        int B = (int)req->count;
        if (B < 2) B = 2;
        if (B > 4) B = 4;
        int Td = (B <= 2) ? 16 : 32;
        PipeT *Pd = (Td == 16) ? P : P32;
        id<MTLBuffer> draft_send = (Td == 16) ? mix_send16 : mix_send32;
        int do_commit = (req->flags & TP2_DFLAG_COMMIT) != 0u;
        int top_k = (int)((req->flags >> TP2_DFLAG_TOPK_SHIFT) & TP2_DFLAG_TOPK_MASK);
        if (top_k < 1) top_k = 16;
        if (top_k > 32) top_k = 32;

        // Sync live active slot's drafter slot_pos <-> g_slots[g_active_slot].d_slot_pos!
        if (g_active_slot >= 0 && g_active_slot < g_num_slots) {
            memcpy(g_slots[g_active_slot].d_slot_pos, g_gd.slot_pos, sizeof(g_gd.slot_pos));
        }

        Tp2Slot *S[4];
        int sids[4];
        int n_rows[4];
        for (int b = 0; b < B; b++) {
            sids[b]   = (int)hdr->slot_ids[b];
            S[b]      = &g_slots[sids[b]];
            n_rows[b] = (int)hdr->n_rows[b];
            if (n_rows[b] < 0) n_rows[b] = 0;
            if (n_rows[b] > 8) n_rows[b] = 8;
        }

        // 1. Check pre_kv cache for each slot; run cold fc + ctx_kv fallback for any slot missing pre_kv!
        waitPreKvCPU(P8 ? P8 : P);
        int use_pre_kv[4] = {0, 0, 0, 0};
        uint32_t c_slots[4][16];
        uint32_t c_src[4][16];
        memset(c_slots, 0, sizeof(c_slots));
        memset(c_src, 0, sizeof(c_src));

        for (int b = 0; b < B; b++) {
            if (n_rows[b] <= 0) continue;
            int found_ch = -1;
            if (g_gd.pre_kv_valid > 0) {
                for (int ch = 0; ch < 4; ch++) {
                    if (g_gd.pre_kv_slot[ch] == sids[b]) { found_ch = ch; g_gd.pre_kv_slot[ch] = -1; break; }
                }
            }
            int64_t ctx_pos[8];
            for (int j = 0; j < n_rows[b]; j++) {
                ctx_pos[j] = (int64_t)hdr->commit_p0[b] + (int64_t)j;
                c_slots[b][j] = (uint32_t)(ctx_pos[j] % 2048);
                S[b]->d_slot_pos[c_slots[b][j]] = ctx_pos[j];
            }
            fillDraftRope((float *)g_gd.bccs[b].contents, ctx_pos, n_rows[b]);
            if (found_ch >= 0) {
                use_pre_kv[b] = 1;
                for (int j = 0; j < n_rows[b]; j++) {
                    uint32_t idx = hdr->commit_path[b][j];
                    if (idx >= 8u) idx = 0u;
                    c_src[b][j] = (uint32_t)(found_ch * 8) + idx;
                }
            } else {
                // Rare cold path (e.g. first draft after prefill without pre_kv): run 1-slot fc + 5L ctx_kv on P8
                const uint16_t *rsrc[8];
                for (int j = 0; j < n_rows[b]; j++) {
                    uint32_t idx = hdr->commit_path[b][j];
                    if (idx >= TP2_MAX_T) idx = 0u;
                    rsrc[j] = S[b]->d_last_taps + (size_t)idx * 12800u;
                }
                uint16_t *fdst = (uint16_t *)g_gd.feat16.contents;
                for (size_t c = 0; c < 12800u; c++) {
                    uint16_t *d = fdst + c * 8u;
                    for (int j = 0; j < n_rows[b]; j++) d[j] = rsrc[j][c];
                    for (int j = n_rows[b]; j < 8; j++) d[j] = 0u;
                }
                [g_m4.alloc[0] reset];
                [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
                {
                    id<MTL4ComputeCommandEncoder> e = [g_m4.cb[0] computeCommandEncoder];
                    [e setArgumentTable:g_m4.at[0]];
                    M4Enc m = {e, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
                    m4DLut4(&m, P8, &g_gd.fc, g_gd.feat16, g_gd.dummy, mix_send16, 1u);
                    [e endEncoding];
                }
                [g_m4.cb[0] endCommandBuffer];
                uint64_t ev_fc = ++P8->spin_val;
                id<MTL4CommandBuffer> cbfc = g_m4.cb[0];
                [g_m4.q4 commit:&cbfc count:1];
                [g_m4.q4 signalEvent:P8->spin_ev value:ev_fc];
                while (P8->spin_ev.signaledValue < ev_fc) {}
                uint32_t sl = shmExchange(shm, seq, (uint32_t)(TP2_HID * 8 * 2));
                add2F16ToF32Scale16((const _Float16 *)shm->send_buf, (const _Float16 *)shm->recv_buf[sl],
                                    (float *)g_gd.fused32.contents, TP2_HID * 8u);
                shmRelease(shm, *seq);
                [g_m4.alloc[1] reset];
                [g_m4.cb[1] beginCommandBufferWithAllocator:g_m4.alloc[1]];
                {
                    id<MTL4ComputeCommandEncoder> e = [g_m4.cb[1] computeCommandEncoder];
                    [e setArgumentTable:g_m4.at[1]];
                    M4Enc m = {e, g_m4.at[1], (uint8_t *)g_m4.cbuf[1].contents, g_m4.cbuf[1].gpuAddress, 0u};
                    float ms1 = 1.0f;
                    [m.e setComputePipelineState:P8->d_rms];
                    m4Buf(&m, g_gd.fused32, 0, 0); m4Buf(&m, g_gd.hidden_norm, 0, 1);
                    m4Buf(&m, g_gd.fused16, 0, 2); m4Bytes(&m, &ms1, 4, 3);
                    [m.e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    m4Bar(&m);
                    const NSUInteger kv_stride = 512u * 8u * 4u;
                    for (int ll = 0; ll < 5; ll++) {
                        m4DLut4Off(&m, P8, &g_gd.L[ll].k, g_gd.fused16, g_gd.k32, (NSUInteger)ll * kv_stride, g_gd.dummy, 0u);
                        m4DLut4Off(&m, P8, &g_gd.L[ll].v, g_gd.fused16, g_gd.v32, (NSUInteger)ll * kv_stride, g_gd.dummy, 0u);
                    }
                    m4Bar(&m);
                    for (int ll = 0; ll < 5; ll++) {
                        [m.e setComputePipelineState:P8->d_ckv];
                        m4Buf(&m, g_gd.k32, (NSUInteger)ll * kv_stride, 0); m4Buf(&m, g_gd.v32, (NSUInteger)ll * kv_stride, 1);
                        m4Buf(&m, g_gd.L[ll].kn, 0, 2); m4Buf(&m, g_gd.bccs[b], 0, 3);
                        m4Bytes(&m, c_slots[b], 32, 4); m4Buf(&m, S[b]->d_ring_K[ll], 0, 5); m4Buf(&m, S[b]->d_ring_V[ll], 0, 6);
                        [m.e dispatchThreadgroups:MTLSizeMake(4, (NSUInteger)n_rows[b], 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [e endEncoding];
                }
                [g_m4.cb[1] endCommandBuffer];
                uint64_t ev_kv = ++P8->spin_val;
                id<MTL4CommandBuffer> cbkv = g_m4.cb[1];
                [g_m4.q4 commit:&cbkv count:1];
                [g_m4.q4 signalEvent:P8->spin_ev value:ev_kv];
                while (P8->spin_ev.signaledValue < ev_kv) {}
            }
        }
        int any_pkv_left = 0;
        for (int k = 0; k < 4; k++) if (g_gd.pre_kv_slot[k] >= 0) any_pkv_left = 1;
        if (!any_pkv_left) g_gd.pre_kv_valid = 0;
        if (g_active_slot >= 0 && g_active_slot < g_num_slots) {
            memcpy(g_gd.slot_pos, g_slots[g_active_slot].d_slot_pos, sizeof(g_gd.slot_pos));
        }

        // 2. Fill bx32 [5120, Td] (anchor + 7 mask_emb per slot), bqcs[b], bvis[b], dap[b]!
        {
            float *bx32 = (float *)g_gd.bx32.contents;
            const float16_t *me = (const float16_t *)g_gd.mask_emb.contents;
            const float16_t *aps[4];
            for (int b = 0; b < B; b++) {
                int32_t aid = hdr->anc_id[b];
                if (aid < 0 || (uint32_t)aid >= TP2_VOCAB || !R->emb_fp16) aid = 0;
                aps[b] = (const float16_t *)(R->emb_fp16 + (size_t)aid * TP2_HID);
            }
            for (int c = 0; c < 5120; c += 4) {
                float32x4_t mv = vcvt_f32_f16(vld1_f16(me + c));
                float m_arr[4]; vst1q_f32(m_arr, mv);
                for (int b = 0; b < B; b++) {
                    float32x4_t av = vcvt_f32_f16(vld1_f16(aps[b] + c));
                    float a_arr[4]; vst1q_f32(a_arr, av);
                    for (int k = 0; k < 4; k++) {
                        float *r = bx32 + (size_t)(c + k) * (size_t)Td + (size_t)(b * 8);
                        float32x4_t vm = vdupq_n_f32(m_arr[k]);
                        vst1q_f32(r, vsetq_lane_f32(a_arr[k], vm, 0));
                        vst1q_f32(r + 4, vm);
                    }
                }
            }
        }
        DraftAttnPrm dap[4];
        memset(dap, 0, sizeof(dap));
        for (int b = 0; b < B; b++) {
            int64_t qpos[8];
            for (int t = 0; t < 8; t++) qpos[t] = (int64_t)hdr->p0[b] + (int64_t)t;
            fillDraftRope((float *)g_gd.bqcs[b].contents, qpos, 8);
            int max_w = -1;
            const int64_t *spos = S[b]->d_slot_pos;
            for (int w = 0; w < 2048; w++) if (spos[w] >= 0) max_w = w;
            uint32_t max_slot = (max_w < 0) ? 0u : (((uint32_t)(max_w + 1) + 127u) & ~127u);
            if (max_slot > 2048u) max_slot = 2048u;
            dap[b].max_slot = max_slot;
            dap[b].ck = 512u;
            dap[b].nc = (max_slot == 0u) ? 1u : ((max_slot + 511u) / 512u);
            dap[b].pad = (uint32_t)(b * 8); // t_off inside draft_attn_ring_b!
            uint8_t *vis = (uint8_t *)g_gd.bvis[b].contents;
            if (max_slot > 0u) {
                for (int t = 0; t < 8; t++) {
                    int64_t qp = qpos[t];
                    uint8_t *vr = vis + (size_t)t * 2048u;
                    for (uint32_t w = 0; w < max_slot; w++) {
                        int64_t sp = spos[w];
                        vr[w] = (sp >= 0 && llabs(qp - sp) < 2048) ? 1u : 0u;
                    }
                }
            }
        }

        // 3. Pre-encode L0 Attn CB in slot 0, then run 5 batched drafter layers on Metal 4!
        int cur_slot = 0;
        [g_m4.alloc[0] reset];
        [g_m4.cb[0] beginCommandBufferWithAllocator:g_m4.alloc[0]];
        {
            id<MTL4ComputeCommandEncoder> e = [g_m4.cb[0] computeCommandEncoder];
            [e setArgumentTable:g_m4.at[0]];
            M4Enc m = {e, g_m4.at[0], (uint8_t *)g_m4.cbuf[0].contents, g_m4.cbuf[0].gpuAddress, 0u};
            encodeDraftBatchAttnM4(&m, Pd, P8, 0, B, S, use_pre_kv, n_rows, c_slots, c_src, dap, draft_send);
            [e endEncoding];
        }
        [g_m4.cb[0] endCommandBuffer];

        int use_dq8 = (Td == 32 && g_rdma_q8 && g_t32_4sg == 1);
        uint32_t msg16 = (uint32_t)(TP2_HID * 16 * 2);
        for (int l = 0; l < 5; l++) {
            uint64_t ev_a = ++Pd->spin_val;
            id<MTL4CommandBuffer> cba = g_m4.cb[cur_slot];
            [g_m4.q4 commit:&cba count:1];
            [g_m4.q4 signalEvent:Pd->spin_ev value:ev_a];

            int nxt_slot = cur_slot ^ 1;
            [g_m4.alloc[nxt_slot] reset];
            [g_m4.cb[nxt_slot] beginCommandBufferWithAllocator:g_m4.alloc[nxt_slot]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[nxt_slot] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[nxt_slot]];
                M4Enc m = {e, g_m4.at[nxt_slot], (uint8_t *)g_m4.cbuf[nxt_slot].contents, g_m4.cbuf[nxt_slot].gpuAddress, 0u};
                encodeDraftBatchFfnM4(&m, Pd, l, B, draft_send);
                [e endEncoding];
            }
            [g_m4.cb[nxt_slot] endCommandBuffer];

            while (Pd->spin_ev.signaledValue < ev_a) {}
            if (Td == 16) {
                uint32_t sp = shmExchange16(shm, seq, msg16);
                add2F16((const _Float16 *)shm->send_buf,          (const _Float16 *)shm->recv_buf[sp & 0xffu],        (_Float16 *)g_gd.by16.contents,          40960u);
                add2F16((const _Float16 *)shm->send_buf + 40960u, (const _Float16 *)shm->recv_buf[(sp >> 8) & 0xffu], (_Float16 *)g_gd.by16.contents + 40960u, 40960u);
                shmRelease(shm, *seq);
            } else if (use_dq8) {
                uint32_t sl = shmExchange32Q8(shm, seq);
                add2Q8ToF16_32(shm->pf_send_buf, shm->t32_recv_buf[sl], (_Float16 *)g_gd.by16.contents);
                shmRelease(shm, *seq);
            } else {
                uint32_t sl = shmExchange32(shm, seq);
                add2F16((const _Float16 *)shm->pf_send_buf, (const _Float16 *)shm->t32_recv_buf[sl],
                        (_Float16 *)g_gd.by16.contents, (size_t)TP2_HID * 32u);
                shmRelease(shm, *seq);
            }

            cur_slot = nxt_slot;
            uint64_t ev_f = ++Pd->spin_val;
            id<MTL4CommandBuffer> cbf = g_m4.cb[cur_slot];
            [g_m4.q4 commit:&cbf count:1];
            [g_m4.q4 signalEvent:Pd->spin_ev value:ev_f];

            int nxt_slot2 = cur_slot ^ 1;
            [g_m4.alloc[nxt_slot2] reset];
            [g_m4.cb[nxt_slot2] beginCommandBufferWithAllocator:g_m4.alloc[nxt_slot2]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[nxt_slot2] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[nxt_slot2]];
                M4Enc m = {e, g_m4.at[nxt_slot2], (uint8_t *)g_m4.cbuf[nxt_slot2].contents, g_m4.cbuf[nxt_slot2].gpuAddress, 0u};
                if (l + 1 < 5) {
                    encodeDraftBatchAttnM4(&m, Pd, P8, l + 1, B, S, use_pre_kv, n_rows, c_slots, c_src, dap, draft_send);
                } else {
                    [m.e setComputePipelineState:Pd->d_gc1];
                    m4Buf(&m, g_gd.bx32, 0, 0); m4Buf(&m, g_gd.by16, 0, 1); m4Buf(&m, g_gd.bdyn32, 0, 2); m4Buf(&m, g_gd.L[4].mbase, 0, 3);
                    [m.e dispatchThreadgroups:MTLSizeMake(20, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    m4Bar(&m);
                    [m.e setComputePipelineState:Pd->d_fin];
                    m4Buf(&m, g_gd.bx32, 0, 0); m4Buf(&m, g_gd.final_norm, 0, 1); m4Buf(&m, g_gd.head_nw, 0, 2);
                    m4Buf(&m, g_gd.bx_norm16, 0, 3); m4Buf(&m, g_gd.bhx16, 0, 4); m4Buf(&m, g_gd.br_out, 0, 5);
                    [m.e dispatchThreadgroups:MTLSizeMake(8, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [e endEncoding];
            }
            [g_m4.cb[nxt_slot2] endCommandBuffer];

            while (Pd->spin_ev.signaledValue < ev_f) {}
            if (Td == 16) {
                uint32_t sp = shmExchange16(shm, seq, msg16);
                add2F16((const _Float16 *)shm->send_buf,          (const _Float16 *)shm->recv_buf[sp & 0xffu],        (_Float16 *)g_gd.by16.contents,          40960u);
                add2F16((const _Float16 *)shm->send_buf + 40960u, (const _Float16 *)shm->recv_buf[(sp >> 8) & 0xffu], (_Float16 *)g_gd.by16.contents + 40960u, 40960u);
                shmRelease(shm, *seq);
            } else if (use_dq8) {
                uint32_t sl = shmExchange32Q8(shm, seq);
                add2Q8ToF16_32(shm->pf_send_buf, shm->t32_recv_buf[sl], (_Float16 *)g_gd.by16.contents);
                shmRelease(shm, *seq);
            } else {
                uint32_t sl = shmExchange32(shm, seq);
                add2F16((const _Float16 *)shm->pf_send_buf, (const _Float16 *)shm->t32_recv_buf[sl],
                        (_Float16 *)g_gd.by16.contents, (size_t)TP2_HID * 32u);
                shmRelease(shm, *seq);
            }
            cur_slot = nxt_slot2;
        }

        // 4. Submit Final CB; pre-encode R0 d_hp + background COMMIT_BATCH across all B slots!
        uint64_t ev_fin = ++Pd->spin_val;
        id<MTL4CommandBuffer> cbfin = g_m4.cb[cur_slot];
        [g_m4.q4 commit:&cbfin count:1];
        [g_m4.q4 signalEvent:Pd->spin_ev value:ev_fin];

        int hp_slot = cur_slot ^ 1;
        if (R->rank == 0) {
            [g_m4.alloc[hp_slot] reset];
            [g_m4.cb[hp_slot] beginCommandBufferWithAllocator:g_m4.alloc[hp_slot]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[hp_slot] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[hp_slot]];
                M4Enc m = {e, g_m4.at[hp_slot], (uint8_t *)g_m4.cbuf[hp_slot].contents, g_m4.cbuf[hp_slot].gpuAddress, 0u};
                [m.e setComputePipelineState:Pd->d_hp];
                m4Buf(&m, g_gd.sel_hp, 0, 0); m4Buf(&m, g_gd.bx_norm16, 0, 1); m4Buf(&m, g_gd.bhp_out, 0, 2);
                [m.e dispatchThreadgroups:MTLSizeMake(256, (NSUInteger)B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            [g_m4.cb[hp_slot] endCommandBuffer];
        }

        int any_cm = 0;
        if (do_commit) {
            for (int b = 0; b < B; b++) if (n_rows[b] > 0) any_cm = 1;
        }
        flushPendingCommit(q, P, P8, R);
        // Safety net: if any slot still has last_T != 8 (e.g. T=16 from C=1 EXTEND16), commit it now with P (T=16)
        // instead of corrupting its 48 GDN layers by running P8 (T=8 stride) on T=16 buffers!
        if (any_cm) {
            for (int b = 0; b < B; b++) {
                if (n_rows[b] <= 0 || S[b]->last_T == 8) continue;
                fprintf(stderr, "WORKER R%d WARNING: runDraftBatch slot %d had last_T=%d != 8 (flushing with T=16!)\n",
                        R->rank, sids[b], S[b]->last_T);
                int prev_act = g_active_slot;
                if (prev_act != sids[b]) selectSlot(q.device, q, P, P8, R, sids[b], 0u, 0u, 0);
                TreeGDNPrm tp16; AttnPrm ap16;
                int32_t dp16[16] = {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
                buildTreePrm(&tp16, &ap16, dp16, hdr->commit_path[b], n_rows[b], 16);
                @autoreleasepool { commitRank64(q, P, R, hdr->commit_p0[b], &tp16); }
                if (prev_act >= 0 && prev_act != sids[b]) selectSlot(q.device, q, P, P8, R, prev_act, 0u, 0u, 0);
                n_rows[b] = 0;
            }
            any_cm = 0;
            for (int b = 0; b < B; b++) if (n_rows[b] > 0) any_cm = 1;
        }
        int defer_cm4 = (any_cm && g_inline_cm4);
        if (defer_cm4) {
            memset(&g_pend_cm4, 0, sizeof g_pend_cm4);
            int32_t dummy_p[16] = {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
            int k = 0;
            for (int b = 0; b < B; b++) {
                if (n_rows[b] <= 0) continue;
                AttnPrm ap_cm;
                g_pend_cm4.sids[k] = sids[b];
                g_pend_cm4.p0[k]   = hdr->commit_p0[b];
                buildTreePrm(&g_pend_cm4.tp[k], &ap_cm, dummy_p, hdr->commit_path[b], n_rows[b], 8);
                k++;
            }
            g_pend_cm4.B = k;
            g_pend_cm4.valid = (k > 0);
            any_cm = 0;
        }
        if (any_cm) {
            waitM4PendingCommitCPU();
            [g_m4.alloc[2] reset];
            [g_m4.cb[2] beginCommandBufferWithAllocator:g_m4.alloc[2]];
            {
                id<MTL4ComputeCommandEncoder> e = [g_m4.cb[2] computeCommandEncoder];
                [e setArgumentTable:g_m4.at[2]];
                M4Enc m = {e, g_m4.at[2], (uint8_t *)g_m4.cbuf[2].contents, g_m4.cbuf[2].gpuAddress, 0u};
                int32_t dummy_p[16] = {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
                for (int b = 0; b < B; b++) {
                    if (n_rows[b] <= 0) continue;
                    TreeGDNPrm tp_cm; AttnPrm ap_cm;
                    buildTreePrm(&tp_cm, &ap_cm, dummy_p, hdr->commit_path[b], n_rows[b], 8);
                    uint32_t p0_cm = hdr->commit_p0[b], lm_cm = S[b]->Lmax;
                    uint32_t o_tp = (m.coff + 15u) & ~15u; memcpy(m.cp + o_tp, &tp_cm, sizeof(tp_cm)); m.coff = o_tp + (uint32_t)sizeof(tp_cm);
                    uint32_t o_p0 = (m.coff + 15u) & ~15u; memcpy(m.cp + o_p0, &p0_cm, 4); m.coff = o_p0 + 4u;
                    uint32_t o_lm = (m.coff + 15u) & ~15u; memcpy(m.cp + o_lm, &lm_cm, 4); m.coff = o_lm + 4u;
                    uint64_t gpu_tp = m.cgpu + (uint64_t)o_tp, gpu_p0 = m.cgpu + (uint64_t)o_p0, gpu_lm = m.cgpu + (uint64_t)o_lm;
                    for (int i = 0; i < R->n_layers; i++) {
                        if (!R->L[i].is_attn) {
                            [m.e setComputePipelineState:P8->g_conv_c];
                            m4Buf(&m, S[b]->gdn_pqkv[i], 0, 0); m4Buf(&m, S[b]->gdn_CS[i], 0, 1);
                            [m.at setAddress:gpu_tp atIndex:2];
                            [m.e dispatchThreadgroups:MTLSizeMake((5120u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [m.e setComputePipelineState:P8->g_rec_c];
                            m4Buf(&m, S[b]->gdn_pkh[i], 0, 0); m4Buf(&m, S[b]->gdn_pdec[i], 0, 1);
                            m4Buf(&m, S[b]->gdn_pU[i], 0, 2); m4Buf(&m, S[b]->gdn_S[i], 0, 3);
                            [m.at setAddress:gpu_tp atIndex:4];
                            [m.e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [m.e setComputePipelineState:P8->a_comp];
                            m4Buf(&m, S[b]->K8[i], 0, 0); m4Buf(&m, S[b]->KS[i], 0, 1);
                            m4Buf(&m, S[b]->V8[i], 0, 2); m4Buf(&m, S[b]->VS[i], 0, 3);
                            [m.at setAddress:gpu_tp atIndex:4];
                            [m.at setAddress:gpu_p0 atIndex:5];
                            [m.at setAddress:gpu_lm atIndex:6];
                            m4Buf(&m, S[b]->Vf[i], 0, 7);
                            [m.e dispatchThreadgroups:MTLSizeMake(256, 2, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        }
                    }
                }
                [e endEncoding];
            }
            [g_m4.cb[2] endCommandBuffer];
        }
        while (Pd->spin_ev.signaledValue < ev_fin) {}
        double t_gpu = now_us();

        uint64_t ev_hp = 0;
        if (R->rank == 0) {
            ev_hp = ++Pd->spin_val;
            id<MTL4CommandBuffer> cbhp = g_m4.cb[hp_slot];
            [g_m4.q4 commit:&cbhp count:1];
            [g_m4.q4 signalEvent:Pd->spin_ev value:ev_hp];
        }
        if (any_cm) {
            uint64_t ev_cm = ++Pd->spin_val;
            id<MTL4CommandBuffer> cbcm = g_m4.cb[2];
            [g_m4.q4 commit:&cbcm count:1];
            [g_m4.q4 signalEvent:Pd->spin_ev value:ev_cm];
            g_m4.cm_ev_obj = Pd->spin_ev;
            g_m4.cm_ev_val = ev_cm;
            g_m4.cm_need_gpu_wait = 1;
        }

        // 5. Packed 2-ANE head_T16: 1 call for B=2 (14 rows), 2 calls for B=3..4 (14 + 7/14 rows)!
        void *hx_buf  = R->head_x;
        void *hy_buf  = R->head_y;
        void *h_bind  = R->head_bind;
        int64_t hx_st = R->head_xst;
        int64_t hy_st = R->head_yst;
        const _Float16 *hy_f16 = (const _Float16 *)CAI.buf_addr(hy_buf);
        const _Float16 *hx_all = (const _Float16 *)g_gd.bhx16.contents;
        size_t tot_rows = (size_t)B * 7u;
        size_t ids_b = tot_rows * (size_t)top_k * sizeof(uint32_t);
        uint32_t *out_ids  = (R->rank == 0 && ctrl) ? (uint32_t *)ctrl->xfer : NULL;
        float    *out_vals = (R->rank == 0 && ctrl) ? (float *)(ctrl->xfer + ids_b) : NULL;
        char err[2048] = {0};

        double dh_p0 = 0, dh_p1 = 0, dh_tk0 = 0, dh_tk1 = 0;
        if (B >= 3 && g_ane_started) {
            // Pipelined 2-pair head: overlap pair 0 TopK+RDMA+merge 100% behind pair 1 ANE (uses head_T8 when B==3!)
            int ib1 = (B >= 4) ? 3 : -1;
            int n1_rows = (ib1 >= 0) ? 14 : 7;
            int use_t8_p1 = (ib1 < 0 && R->has_dyn_t8 && R->head_bind8 != NULL);
            void *h1_bind = use_t8_p1 ? R->head_bind8 : h_bind;
            const _Float16 *hy1_f16 = use_t8_p1 ? (const _Float16 *)CAI.buf_addr(R->head_y8) : hy_f16;
            int64_t hy1_st = use_t8_p1 ? R->head_yst8 : hy_st;

            double th0 = g_prof ? now_us() : 0.0;
            packDraftPairToANE16(hx_all, 0, 1, (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
            if (CAI.run(1, &h_bind, NULL, err, sizeof err) != 0) die("ANE draft_batch head p0: %s", err);
            double th1 = g_prof ? now_us() : 0.0;
            if (g_prof) dh_p0 = (th1 - th0) / 1e3;
            snapshotHy16(hy_f16, hy_st, 14);
            if (use_t8_p1) {
                packToANE(hx_all + (size_t)2 * (5120u * 8u), (_Float16 *)CAI.buf_addr(R->head_x8), R->head_xst8, 8);
            } else {
                packDraftPairToANE16(hx_all, 2, ib1, (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
            }
            uint64_t h1_seq = aneEnqueuePrepacked(h1_bind, -1);

            double th2 = g_prof ? now_us() : 0.0;
            BestTok *loc_tk = (BestTok *)shm->send_buf;
            localHeadTopKBuf(g_hy_snap, (int64_t)TP2_V_HALF, R->rank, 14, top_k, loc_tk);
            uint32_t slh = shmExchange(shm, seq, (uint32_t)(TP2_HID * 8 * 2));
            if (R->rank == 0 && out_ids) {
                const BestTok *peer_tk = (const BestTok *)shm->recv_buf[slh];
                for (int d = 0; d < 14; d++) {
                    BestTok dummy_best;
                    mergeTopKRow(loc_tk + (size_t)d * top_k, peer_tk + (size_t)d * top_k,
                                 top_k, out_ids + (size_t)d * top_k, out_vals + (size_t)d * top_k, &dummy_best);
                }
            }
            shmRelease(shm, *seq);
            double th3 = g_prof ? now_us() : 0.0;
            if (g_prof) dh_tk0 = (th3 - th2) / 1e3;

            aneWaitSeq(h1_seq, NULL, NULL);
            double th4 = g_prof ? now_us() : 0.0;
            if (g_prof) dh_p1 = (th4 - th1) / 1e3;
            localHeadTopKBuf(hy1_f16, hy1_st, R->rank, n1_rows, top_k, loc_tk);
            slh = shmExchange(shm, seq, (uint32_t)(TP2_HID * 8 * 2));
            if (R->rank == 0 && out_ids) {
                const BestTok *peer_tk = (const BestTok *)shm->recv_buf[slh];
                for (int d = 0; d < n1_rows; d++) {
                    BestTok dummy_best;
                    mergeTopKRow(loc_tk + (size_t)d * top_k, peer_tk + (size_t)d * top_k,
                                 top_k, out_ids + (size_t)(14 + d) * top_k, out_vals + (size_t)(14 + d) * top_k, &dummy_best);
                }
            }
            shmRelease(shm, *seq);
            if (g_prof) dh_tk1 = (now_us() - th4) / 1e3;
        } else {
            for (int pair = 0; pair * 2 < B; pair++) {
                int ia = pair * 2;
                int ib = (ia + 1 < B) ? (ia + 1) : -1;
                int n_pair_rows = (ib >= 0) ? 14 : 7;
                packDraftPairToANE16(hx_all, ia, ib, (_Float16 *)CAI.buf_addr(hx_buf), hx_st);
                if (CAI.run(1, &h_bind, NULL, err, sizeof err) != 0) die("ANE draft_batch head p%d: %s", pair, err);
                BestTok *loc_tk = (BestTok *)shm->send_buf;
                localHeadTopKBuf(hy_f16, hy_st, R->rank, n_pair_rows, top_k, loc_tk);
                uint32_t slh = shmExchange(shm, seq, (uint32_t)(TP2_HID * 8 * 2));
                if (R->rank == 0 && out_ids) {
                    const BestTok *peer_tk = (const BestTok *)shm->recv_buf[slh];
                    int row_base = ia * 7;
                    for (int d = 0; d < n_pair_rows; d++) {
                        BestTok dummy_best;
                        mergeTopKRow(loc_tk + (size_t)d * top_k, peer_tk + (size_t)d * top_k,
                                     top_k, out_ids + (size_t)(row_base + d) * top_k,
                                     out_vals + (size_t)(row_base + d) * top_k, &dummy_best);
                    }
                }
                shmRelease(shm, *seq);
            }
        }
        if (ev_hp) { while (Pd->spin_ev.signaledValue < ev_hp) {} }
        if (R->rank == 0 && ctrl) {
            memcpy(ctrl->xfer + 2u * ids_b, g_gd.br_out.contents, (size_t)B * 8u * sizeof(float));
            memcpy(ctrl->xfer + 2u * ids_b + (size_t)B * 8u * sizeof(float), g_gd.bhp_out.contents, (size_t)B * 7u * 256u * 2u);
        }
        double t_end = now_us();
        if (g_prof) {
            static uint64_t db_cnt = 0;
            if (g_prof >= 2 || ((++db_cnt) & 7u) == 1u) {
                printf("PROF R%d DRAFT_BATCH B=%d Td=%d | total=%.1f ms (gpu5L=%.1f head=%.1f [p0=%.1f p1=%.1f tk0=%.1f tk1=%.1f])\n",
                       R->rank, B, Td, (t_end - t0) / 1e3, (t_gpu - t0) / 1e3, (t_end - t_gpu) / 1e3,
                       dh_p0, dh_p1, dh_tk0, dh_tk1);
                fflush(stdout);
            }
        }
        if (resp) {
            resp->status    = 0;
            resp->T         = (uint32_t)tot_rows;
            resp->Lmax      = R->Lmax;
            resp->ms_layers = (float)((t_gpu - t0) / 1e3);
            resp->ms_head   = (float)((t_end - t_gpu) / 1e3);
            resp->ms_commit = 0.0f;
            resp->ms_total  = (float)((t_end - t0) / 1e3);
        }
    }
}

static BestTok runPrefillHead1(Rank64 *R, Tp2Shm *shm, uint64_t *seq, Tp2CtrlShm *ctrl,
                               const _Float16 *x_src, int col, int T_src, const char *tag) {
    int use_t8 = R->has_dyn_t8;
    void *hx_buf = use_t8 ? R->head_x8 : R->head_x;
    void *hy_buf = use_t8 ? R->head_y8 : R->head_y;
    void *h_bind = use_t8 ? R->head_bind8 : R->head_bind;
    int64_t hx_st = use_t8 ? R->head_xst8 : R->head_xst;
    int64_t hy_st = use_t8 ? R->head_yst8 : R->head_yst;
    int h_T = use_t8 ? 8 : R->T;
    if (!h_bind) die("want_logits on prefill-only worker without head (%s)", tag);
    char err[2048] = {0};
    packSingleColToANE(x_src, col, T_src, (_Float16 *)CAI.buf_addr(hx_buf), hx_st, h_T);
    if (CAI.run(1, &h_bind, NULL, err, sizeof err) != 0) die("ANE head (%s): %s", tag, err);

    BestTok best[TP2_MAX_T];
    localHeadArgmaxBuf((const _Float16 *)CAI.buf_addr(hy_buf), hy_st, R->rank, 1, best);
    uint32_t msgBytes = (uint32_t)(TP2_HID * h_T * 2);
    memcpy(shm->send_buf, best, sizeof(BestTok));
    uint32_t slh = shmExchange(shm, seq, msgBytes);
    const BestTok *peer_b = (const BestTok *)shm->recv_buf[slh];
    BestTok best0 = (peer_b[0].val > best[0].val) ? peer_b[0] : best[0];
    shmRelease(shm, *seq);

    const uint16_t *hy = (const uint16_t *)CAI.buf_addr(hy_buf);
    uint32_t half_bytes = (uint32_t)((size_t)TP2_V_HALF * 2);
    if (R->rank == 0) {
        memcpy(ctrl->logits, hy, half_bytes);
        shmRecvBulk(shm, seq, ctrl->logits + TP2_V_HALF, half_bytes, 0);
    } else {
        shmSendBulk(shm, seq, hy, half_bytes);
    }
    return best0;
}

// ---- Option B: Core 64-Layer T=64 Prefill Step (in-place state update, optional taps + last-token logits) ----------
static void runPrefill64(id<MTLCommandQueue> q, PipeT *P64, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                         id<MTLBuffer> xbuf64, id<MTLBuffer> mix_send64, Tp2CtrlShm *ctrl,
                         const Tp2Req *req, Tp2Resp *resp) {
    kaTouch();
    uint32_t nv = req->count;
    int32_t depths64[TP2_PF_T];
    for (int t = 0; t < TP2_PF_T; t++) depths64[t] = t;
    fillRoPEForDepths((float *)P64->cs.contents, req->p0, depths64, TP2_PF_T);

    char err[2048] = {0};
    double t0 = now_us();
    int next_tap = 0;
    int want_taps = (ctrl != NULL) && ((req->flags & 2u) != 0);
    int want_logits = ((req->flags & 1u) != 0);

    for (int i = 0; i < R->n_layers; i++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encodeHalfMixerPF64(e, P64, &R->L[i], R->Lmax, xbuf64, mix_send64, P64->cs, req->p0, nv);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        uint32_t sl1 = shmExchange64(shm, seq);
        int use_pair1 = (R->has_pf64_2 && !R->ane_bind64f[i]);
        void *ax = use_pair1 ? R->ane_xa64_2[0] : pf64XBuf(R, i);
        void *ay = use_pair1 ? R->ane_ya64_2[0] : pf64YBuf(R, i);
        void *abind = use_pair1 ? R->ane_bind64_2[0][i] : pf64Bind(R, i);
        int64_t axst = use_pair1 ? R->ane_xst64_2 : pf64Xst(R, i);
        int64_t ayst = use_pair1 ? R->ane_yst64_2 : pf64Yst(R, i);
        add3AndPackANE((_Float16 *)xbuf64.contents, (const _Float16 *)shm->pf_send_buf,
                       (const _Float16 *)shm->pf_recv_buf[sl1],
                       (_Float16 *)CAI.buf_addr(ax), axst, TP2_PF_T);
        if (use_pair1) packToANE((const _Float16 *)xbuf64.contents, (_Float16 *)CAI.buf_addr(R->ane_xb64_2[0]), axst, TP2_PF_T);
        shmRelease(shm, *seq);

        if (R->pf_gpu_ch[i] == 0) {
            if (CAI.run(1, &abind, NULL, err, sizeof err) != 0) die("ANE pf64 L%d: %s", i, err);
            unpackFromANE((const _Float16 *)CAI.buf_addr(ay), ayst, (_Float16 *)shm->pf_send_buf, TP2_PF_T);
        } else {
            @autoreleasepool {
                id<MTLCommandBuffer> cbf = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlicePF64(ef, P64, &R->L[i], R->pf_gpu_ch[i], xbuf64, P64->ffn_y16);
                [ef endEncoding]; [cbf commit];
                if (CAI.run(1, &abind, NULL, err, sizeof err) != 0) die("ANE pf64 L%d: %s", i, err);
                [cbf waitUntilCompleted];
            }
            sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(ay), ayst,
                            (const _Float16 *)P64->ffn_y16.contents, (_Float16 *)shm->pf_send_buf, TP2_PF_T);
        }
        uint32_t sl2 = shmExchange64(shm, seq);
        add3InPlace((_Float16 *)xbuf64.contents, (const _Float16 *)shm->pf_send_buf,
                    (const _Float16 *)shm->pf_recv_buf[sl2], TP2_PF_T);
        shmRelease(shm, *seq);

        if (want_taps && next_tap < TP2_NTAPS && i == TAP_LAYERS[next_tap]) {
            captureTapNV((const uint16_t *)xbuf64.contents, (uint16_t *)ctrl->xfer, next_tap, (int)nv, TP2_PF_T);
            next_tap++;
        }
    }
    atomic_store_explicit(&g_gpu_busy, 0, memory_order_release);
    double t_lay = now_us();

    BestTok best0 = {-1e30f, 0};
    if (want_logits) {
        best0 = runPrefillHead1(R, shm, seq, ctrl, (const _Float16 *)xbuf64.contents, (int)(nv - 1), TP2_PF_T, "pf64");
    }

    double t_end = now_us();
    if (resp) {
        resp->status = 0;
        resp->T = nv;
        resp->Lmax = R->Lmax;
        resp->reserved = R->has_pf64 ? (TP2_CAP_PF64 | TP2_CAP_PF128 | TP2_CAP_TOPK_RDMA) : TP2_CAP_TOPK_RDMA;
        resp->argmax[0] = best0.tok;
        resp->maxval[0] = best0.val;
        resp->ms_layers = (float)((t_lay - t0) / 1e3);
        resp->ms_head   = (float)((t_end - t_lay) / 1e3);
        resp->ms_total  = (float)((t_end - t0) / 1e3);
    }
}

// ---- 2-Stream Pipelined T=128 (2 x T=64) TP2 Prefill (handles any pf_ane_ch / pf_gpu_ch split + drafter taps!) -----
typedef struct {
    id<MTLBuffer> xA, xB;   // 640 KB each: residual stream for Stream A [p0..p0+63] and Stream B [p0+64..p0+127]
    id<MTLBuffer> mA, mB;   // 640 KB each: half-mixer output for Stream A and Stream B
    id<MTLBuffer> fA, fB;   // 640 KB each: GPU FFN slice output for Stream A and Stream B
    id<MTLBuffer> csA, csB; // 32 KB each:  RoPE cos/sin for Stream A and Stream B
    _Float16 *ane_yA, *ane_yB;
} Pf128Bufs;

static void runPrefill128(id<MTLCommandQueue> q, PipeT *P64, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                          Pf128Bufs *B, Tp2CtrlShm *ctrl, const Tp2Req *req, Tp2Resp *resp) {
    kaTouch();
    uint32_t nv_tot = req->count;
    uint32_t pA = req->p0, nvA = TP2_PF_T;
    uint32_t pB = req->p0 + TP2_PF_T, nvB = nv_tot - TP2_PF_T;
    int32_t depths64[TP2_PF_T];
    for (int t = 0; t < TP2_PF_T; t++) depths64[t] = t;
    fillRoPEForDepths((float *)B->csA.contents, pA, depths64, TP2_PF_T);
    fillRoPEForDepths((float *)B->csB.contents, pB, depths64, TP2_PF_T);

    double t0 = now_us();
    double pf_gmix = 0, pf_gffn = 0, pf_ane_busy = 0, pf_ane_wait = 0, pf_rdma_wait = 0, pf_cpu = 0;
    int next_tap_a = 0, next_tap_b = 0;
    int want_taps = (ctrl != NULL) && ((req->flags & 2u) != 0);
    int want_logits = ((req->flags & 1u) != 0);
    uint16_t *taps_a_dst = want_taps ? (uint16_t *)ctrl->xfer : NULL;
    uint16_t *taps_b_dst = want_taps ? ((uint16_t *)ctrl->xfer + (size_t)TP2_PF_T * TP2_NTAPS * TP2_HID) : NULL;

    id<MTLCommandBuffer> cb_mA = nil;
    uint64_t seq_ffnB = 0;

    for (int i = 0; i < R->n_layers; i++) {
        @autoreleasepool {
            if (i == 0) {
                cb_mA = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb_mA computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixerPF64(e, P64, &R->L[0], R->Lmax, B->xA, B->mA, B->csA, pA, nvA);
                [e endEncoding];
                [cb_mA commit];
            } else {
                double tr0 = g_prof ? now_us() : 0.0;
                uint32_t sl_fb = shmWaitExchange64(shm, seq_ffnB);
                double tc0 = g_prof ? now_us() : 0.0;
                if (g_prof) pf_rdma_wait += (tc0 - tr0);
                add3InPlace((_Float16 *)B->xB.contents, (const _Float16 *)shm->pf_send_buf,
                            (const _Float16 *)shm->pf_recv_buf[sl_fb], TP2_PF_T);
                shmRelease(shm, seq_ffnB);
                if (g_prof) pf_cpu += (now_us() - tc0);
                if (want_taps && next_tap_b < TP2_NTAPS && (i - 1) == TAP_LAYERS[next_tap_b]) {
                    captureTapNV((const uint16_t *)B->xB.contents, taps_b_dst, next_tap_b, (int)nvB, TP2_PF_T);
                    next_tap_b++;
                }
            }

            id<MTLCommandBuffer> cb_mB = [q commandBufferWithUnretainedReferences];
            {
                id<MTLComputeCommandEncoder> e = [cb_mB computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixerPF64(e, P64, &R->L[i], R->Lmax, B->xB, B->mB, B->csB, pB, nvB);
                [e endEncoding];
                [cb_mB commit];
            }

            [cb_mA waitUntilCompleted];
            if (g_prof) pf_gmix += cbGpuUs(cb_mA);
            cb_mA = nil;
            double tc0 = g_prof ? now_us() : 0.0;
            memcpy(shm->pf_send_buf, B->mA.contents, SHM_PF_BYTES);
            double tr0 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_cpu += (tr0 - tc0);
            uint64_t seq_mA = shmStartExchange64(shm, seq);
            uint32_t sl_mA = shmWaitExchange64(shm, seq_mA);
            double tc1 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_rdma_wait += (tc1 - tr0);
            add3InPlace((_Float16 *)B->xA.contents, (const _Float16 *)shm->pf_send_buf,
                        (const _Float16 *)shm->pf_recv_buf[sl_mA], TP2_PF_T);
            shmRelease(shm, seq_mA);
            if (g_prof) pf_cpu += (now_us() - tc1);

            uint64_t aseqA = 0;
            if (!R->has_pf64_2) {
                aseqA = aneEnqueue(pf64Bind(R, i), (const _Float16 *)B->xA.contents, B->ane_yA,
                                   pf64XBuf(R, i), pf64YBuf(R, i), pf64Xst(R, i), pf64Yst(R, i), i);
            }
            id<MTLCommandBuffer> cb_fA = nil;
            if (R->pf_gpu_ch[i] > 0) {
                cb_fA = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> ef = [cb_fA computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlicePF64(ef, P64, &R->L[i], R->pf_gpu_ch[i], B->xA, B->fA);
                [ef endEncoding];
                [cb_fA commit];
            }

            [cb_mB waitUntilCompleted];
            if (g_prof) pf_gmix += cbGpuUs(cb_mB);
            double tc2 = g_prof ? now_us() : 0.0;
            memcpy(shm->pf_send_buf, B->mB.contents, SHM_PF_BYTES);
            double tr1 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_cpu += (tr1 - tc2);
            uint64_t seq_mB = shmStartExchange64(shm, seq);
            uint32_t sl_mB = shmWaitExchange64(shm, seq_mB);
            double tc3 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_rdma_wait += (tc3 - tr1);
            add3InPlace((_Float16 *)B->xB.contents, (const _Float16 *)shm->pf_send_buf,
                        (const _Float16 *)shm->pf_recv_buf[sl_mB], TP2_PF_T);
            shmRelease(shm, seq_mB);
            if (g_prof) pf_cpu += (now_us() - tc3);

            uint64_t aseqB = 0;
            if (R->has_pf64_2) {
                aseqA = aneEnqueuePair(R->ane_bind64_2[0][i], (const _Float16 *)B->xA.contents, (const _Float16 *)B->xB.contents,
                                       B->ane_yA, B->ane_yB, R->ane_xa64_2[0], R->ane_xb64_2[0], R->ane_ya64_2[0], R->ane_yb64_2[0],
                                       R->ane_xst64_2, R->ane_yst64_2, i);
                aseqB = aseqA;
            } else {
                aseqB = aneEnqueue(pf64Bind(R, i), (const _Float16 *)B->xB.contents, B->ane_yB,
                                   pf64XBuf(R, i), pf64YBuf(R, i), pf64Xst(R, i), pf64Yst(R, i), i);
            }
            id<MTLCommandBuffer> cb_fB = nil;
            if (R->pf_gpu_ch[i] > 0) {
                cb_fB = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> ef = [cb_fB computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlicePF64(ef, P64, &R->L[i], R->pf_gpu_ch[i], B->xB, B->fB);
                [ef endEncoding];
                [cb_fB commit];
            }

            aneWaitSeq(aseqA, &pf_ane_busy, &pf_ane_wait);
            if (cb_fA) { [cb_fA waitUntilCompleted]; if (g_prof) pf_gffn += cbGpuUs(cb_fA); cb_fA = nil; }
            double tc4 = g_prof ? now_us() : 0.0;
            if (R->pf_gpu_ch[i] > 0) sumCompactAndGpuFFN(B->ane_yA, (const _Float16 *)B->fA.contents, (_Float16 *)shm->pf_send_buf, TP2_PF_T);
            else memcpy(shm->pf_send_buf, B->ane_yA, SHM_PF_BYTES);
            double tr2 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_cpu += (tr2 - tc4);
            uint64_t seq_fA = shmStartExchange64(shm, seq);
            uint32_t sl_fA = shmWaitExchange64(shm, seq_fA);
            double tc5 = g_prof ? now_us() : 0.0;
            if (g_prof) pf_rdma_wait += (tc5 - tr2);
            add3InPlace((_Float16 *)B->xA.contents, (const _Float16 *)shm->pf_send_buf,
                        (const _Float16 *)shm->pf_recv_buf[sl_fA], TP2_PF_T);
            shmRelease(shm, seq_fA);
            if (g_prof) pf_cpu += (now_us() - tc5);
            if (want_taps && next_tap_a < TP2_NTAPS && i == TAP_LAYERS[next_tap_a]) {
                captureTapNV((const uint16_t *)B->xA.contents, taps_a_dst, next_tap_a, (int)nvA, TP2_PF_T);
                next_tap_a++;
            }

            if (i + 1 < R->n_layers) {
                cb_mA = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> en = [cb_mA computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixerPF64(en, P64, &R->L[i + 1], R->Lmax, B->xA, B->mA, B->csA, pA, nvA);
                [en endEncoding];
                [cb_mA commit];
            }

            if (!R->has_pf64_2) aneWaitSeq(aseqB, &pf_ane_busy, &pf_ane_wait);
            if (cb_fB) { [cb_fB waitUntilCompleted]; if (g_prof) pf_gffn += cbGpuUs(cb_fB); cb_fB = nil; }
            double tc6 = g_prof ? now_us() : 0.0;
            if (R->pf_gpu_ch[i] > 0) sumCompactAndGpuFFN(B->ane_yB, (const _Float16 *)B->fB.contents, (_Float16 *)shm->pf_send_buf, TP2_PF_T);
            else memcpy(shm->pf_send_buf, B->ane_yB, SHM_PF_BYTES);
            if (g_prof) pf_cpu += (now_us() - tc6);
            seq_ffnB = shmStartExchange64(shm, seq);
        }
    }

    {
        double tr0 = g_prof ? now_us() : 0.0;
        uint32_t sl_fb = shmWaitExchange64(shm, seq_ffnB);
        double tc0 = g_prof ? now_us() : 0.0;
        if (g_prof) pf_rdma_wait += (tc0 - tr0);
        add3InPlace((_Float16 *)B->xB.contents, (const _Float16 *)shm->pf_send_buf,
                    (const _Float16 *)shm->pf_recv_buf[sl_fb], TP2_PF_T);
        shmRelease(shm, seq_ffnB);
        if (g_prof) pf_cpu += (now_us() - tc0);
        if (want_taps && next_tap_b < TP2_NTAPS && (R->n_layers - 1) == TAP_LAYERS[next_tap_b]) {
            captureTapNV((const uint16_t *)B->xB.contents, taps_b_dst, next_tap_b, (int)nvB, TP2_PF_T);
            next_tap_b++;
        }
    }
    atomic_store_explicit(&g_gpu_busy, 0, memory_order_release);
    double t_lay = now_us();
    if (g_prof) {
        uint64_t cnt = ++g_prof_cnt;
        if (g_prof >= 2 || (cnt & 7u) == 1u) {
            double wl = (t_lay - t0) / 1e3;
            double scale64 = (double)TP2_NLAYERS / (double)R->n_layers;
            printf("PROF R%d PF128(%dL,%uK+%uK/%uK+%uK) p0=%u nv=%u | wall=%.1f ms (64L_eq=%.1f ms, %.0f tok/s) | gpu_mix=%.1f gpu_ffn=%.1f (gpu=%.0f%%) | ane_busy=%.1f ane_wait=%.1f | rdma_wait=%.1f | cpu=%.1f\n",
                   R->rank, R->n_layers, R->pf_ane_gdn / 1024u, R->pf_gpu_gdn / 1024u, R->pf_ane_attn / 1024u, R->pf_gpu_attn / 1024u, req->p0, nv_tot,
                   wl, wl * scale64, (double)nv_tot * 1e3 / fmax(wl * scale64, 0.001),
                   pf_gmix / 1e3, pf_gffn / 1e3, 100.0 * (pf_gmix + pf_gffn) / fmax(t_lay - t0, 1.0),
                   pf_ane_busy / 1e3, pf_ane_wait / 1e3, pf_rdma_wait / 1e3, pf_cpu / 1e3);
            fflush(stdout);
        }
    }

    BestTok best0 = {-1e30f, 0};
    if (want_logits) {
        best0 = runPrefillHead1(R, shm, seq, ctrl, (const _Float16 *)B->xB.contents, (int)(nvB - 1), TP2_PF_T, "pf128");
    }

    double t_end = now_us();
    if (resp) {
        resp->status = 0;
        resp->T = nv_tot;
        resp->Lmax = R->Lmax;
        resp->reserved = R->has_pf64 ? (TP2_CAP_PF64 | TP2_CAP_PF128 | TP2_CAP_PF256 | TP2_CAP_TOPK_RDMA) : TP2_CAP_TOPK_RDMA;
        resp->argmax[0] = best0.tok;
        resp->maxval[0] = best0.val;
        resp->ms_layers = (float)((t_lay - t0) / 1e3);
        resp->ms_head   = (float)((t_end - t_lay) / 1e3);
        resp->ms_total  = (float)((t_end - t0) / 1e3);
    }
}

// ---- Bubble-Free Interleaved 4/6-Stream T=256 / T=384 TP2 Prefill (ANY pf_ane_ch / pf_gpu_ch split, 0..4K GPU!) ----
typedef struct {
    id<MTLBuffer> x[6];       // 640 KB each: residual stream for streams s=0..5
    id<MTLBuffer> m[6];       // 640 KB each: half-mixer output for streams s=0..5
    id<MTLBuffer> f[6];       // 640 KB each: GPU FFN slice output for streams s=0..5
    id<MTLBuffer> cs[6];      // 32 KB each:  RoPE cos/sin for streams s=0..5
    _Float16 *ane_y_tmp[6];   // 640 KB each (host aligned): 6-slot ANE FFN outputs for s=0..5 (zero-gap ring!)
    // Native T_GPU=128 fused pair buffers (up to 6 pairs = 768 tok: cross-layer GDN/Attn backlog absorption!)
    id<MTLBuffer> x128[6];    // 1.28 MB each: [5120, 128] fp16 residual for pairs p=0..5
    id<MTLBuffer> m128[6];    // 1.28 MB each: [5120, 128] fp16 half-mixer output for pairs p=0..5
    id<MTLBuffer> f128[6];    // 1.28 MB each: [5120, 128] fp16 GPU FFN slice output for pairs p=0..5
    id<MTLBuffer> cs128[6];   // 64 KB each:   RoPE cos/sin for 128 tokens
    _Float16 *ane_y128[3];    // 1.28 MB each (host aligned): fallback buffer
    // Native T_GPU=256 fused quad buffers (up to 4 quads = 1024 tok: exact 4x1024 = 4096, 1.32x faster cold LUT4 + Ffn4!)
    id<MTLBuffer> x256[4];    // 2.56 MB each: [5120, 256] fp16 residual for quads p=0..3
    id<MTLBuffer> m256[4];    // 2.56 MB each: [5120, 256] fp16 half-mixer output for quads p=0..3
    id<MTLBuffer> f256[4];    // 2.56 MB each: [5120, 256] fp16 GPU FFN slice output for quads p=0..3
    id<MTLBuffer> cs256[4];   // 128 KB each:  RoPE cos/sin for 256 tokens
    // Native T_GPU=512 fused octad buffers (up to 8 octads = 4096 tok: D=4 deep ring, zero-pack Ffn8_1io!)
    id<MTLBuffer> x512[8];    // 5.12 MB each: [5120, 512] fp16 residual for octads p=0..7 (zero-copy ANE IOSurface!)
    id<MTLBuffer> m512[8];    // 5.12 MB each: [5120, 512] fp16 half-mixer output for octads p=0..7
    id<MTLBuffer> f512[8];    // 5.12 MB each: [5120, 512] fp16 GPU FFN slice output for octads p=0..7
    id<MTLBuffer> cs512[8];   // 256 KB each:  RoPE cos/sin for 512 tokens
} Pf256Bufs;

static void runPrefill256(id<MTLCommandQueue> q, PipeT *P64, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                          Pf256Bufs *B, Tp2CtrlShm *ctrl, const Tp2Req *req, Tp2Resp *resp) {
    kaTouch();
    uint32_t nv_tot = req->count;
    uint32_t pS[4], nvS[4];
    for (int s = 0; s < 4; s++) {
        pS[s] = req->p0 + (uint32_t)(s * TP2_PF_T);
        nvS[s] = (s < 3) ? TP2_PF_T : (nv_tot - 3u * TP2_PF_T);
    }
    int32_t depths64[TP2_PF_T];
    for (int t = 0; t < TP2_PF_T; t++) depths64[t] = t;
    for (int s = 0; s < 4; s++) fillRoPEForDepths((float *)B->cs[s].contents, pS[s], depths64, TP2_PF_T);

    double t0 = now_us();
    double pf_gmix = 0, pf_gffn = 0, pf_ane_busy = 0, pf_ane_wait = 0, pf_rdma_wait = 0, pf_cpu = 0;
    int want_logits = ((req->flags & 1u) != 0);
    int want_taps   = ((req->flags & 2u) != 0) && (R->rank == 0) && (ctrl != NULL);
    int next_tap[4] = {0, 0, 0, 0};
    uint16_t *taps_base = want_taps ? (uint16_t *)ctrl->xfer : NULL;

    // Interleaved 4-stream T=64 pipeline (keeps 1-2 GPU CBs + 2-3 ANE ring jobs continuously in flight -> 0 bubbles!):
    //   Exact strict causal order on GPU: Mixer(i,0)->Mixer(i,1)->Mixer(i,2)->Mixer(i,3)->Mixer(i+1,0)->...
    //   Works identically for Full-ANE (pf_gpu_ch=0) AND Hybrid (pf_gpu_ch=1K/2K/3K/4K)!
    id<MTLCommandBuffer> cb_m[4] = {nil, nil, nil, nil};
    id<MTLCommandBuffer> cb_f[4] = {nil, nil, nil, nil};
    uint64_t ane_seq[4] = {0, 0, 0, 0};

    #define QUEUE_MIX(li, ss) do { \
        cb_m[(ss)] = [q commandBufferWithUnretainedReferences]; \
        id<MTLComputeCommandEncoder> _em = [cb_m[(ss)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
        encodeHalfMixerPF64(_em, P64, &R->L[(li)], R->Lmax, B->x[(ss)], B->m[(ss)], B->cs[(ss)], pS[(ss)], nvS[(ss)]); \
        [_em endEncoding]; \
        [cb_m[(ss)] commit]; \
    } while (0)

    #define DRAIN_MIX(li, ss) do { \
        [cb_m[(ss)] waitUntilCompleted]; \
        if (g_prof) pf_gmix += cbGpuUs(cb_m[(ss)]); \
        cb_m[(ss)] = nil; \
        double _tc0 = g_prof ? now_us() : 0.0; \
        memcpy(shm->pf_send_buf, B->m[(ss)].contents, SHM_PF_BYTES); \
        double _tr0 = g_prof ? now_us() : 0.0; \
        if (g_prof) pf_cpu += (_tr0 - _tc0); \
        uint64_t _sm = shmStartExchange64(shm, seq); \
        uint32_t _slm = shmWaitExchange64(shm, _sm); \
        double _tc1 = g_prof ? now_us() : 0.0; \
        if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
        add3InPlace((_Float16 *)B->x[(ss)].contents, (const _Float16 *)shm->pf_send_buf, \
                    (const _Float16 *)shm->pf_recv_buf[_slm], TP2_PF_T); \
        shmRelease(shm, _sm); \
        if (g_prof) pf_cpu += (now_us() - _tc1); \
        ane_seq[(ss)] = aneEnqueue(pf64Bind(R, (li)), (const _Float16 *)B->x[(ss)].contents, B->ane_y_tmp[(ss)], \
                                   pf64XBuf(R, (li)), pf64YBuf(R, (li)), pf64Xst(R, (li)), pf64Yst(R, (li)), (li)); \
        if (R->pf_gpu_ch[(li)] > 0) { \
            cb_f[(ss)] = [q commandBufferWithUnretainedReferences]; \
            id<MTLComputeCommandEncoder> _ef = [cb_f[(ss)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
            encodeGpuFFNSlicePF64(_ef, P64, &R->L[(li)], R->pf_gpu_ch[(li)], B->x[(ss)], B->f[(ss)]); \
            [_ef endEncoding]; \
            [cb_f[(ss)] commit]; \
        } \
    } while (0)

    #define COLLECT_FFN(prev_li, ss, next_li) do { \
        aneWaitSeq(ane_seq[(ss)], &pf_ane_busy, &pf_ane_wait); \
        if (cb_f[(ss)]) { \
            [cb_f[(ss)] waitUntilCompleted]; \
            if (g_prof) pf_gffn += cbGpuUs(cb_f[(ss)]); \
            cb_f[(ss)] = nil; \
        } \
        double _tc0 = g_prof ? now_us() : 0.0; \
        if (R->pf_gpu_ch[(prev_li)] > 0) sumCompactAndGpuFFN(B->ane_y_tmp[(ss)], (const _Float16 *)B->f[(ss)].contents, (_Float16 *)shm->pf_send_buf, TP2_PF_T); \
        else memcpy(shm->pf_send_buf, B->ane_y_tmp[(ss)], SHM_PF_BYTES); \
        double _tr0 = g_prof ? now_us() : 0.0; \
        if (g_prof) pf_cpu += (_tr0 - _tc0); \
        uint64_t _sf = shmStartExchange64(shm, seq); \
        uint32_t _slf = shmWaitExchange64(shm, _sf); \
        double _tc1 = g_prof ? now_us() : 0.0; \
        if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
        add3InPlace((_Float16 *)B->x[(ss)].contents, (const _Float16 *)shm->pf_send_buf, \
                    (const _Float16 *)shm->pf_recv_buf[_slf], TP2_PF_T); \
        shmRelease(shm, _sf); \
        if (g_prof) pf_cpu += (now_us() - _tc1); \
        if (want_taps && next_tap[(ss)] < TP2_NTAPS && (prev_li) == TAP_LAYERS[next_tap[(ss)]]) { \
            captureTapNV((const uint16_t *)B->x[(ss)].contents, taps_base + (size_t)((ss) * TP2_PF_T) * TP2_NTAPS * TP2_HID, \
                         next_tap[(ss)], (int)nvS[(ss)], TP2_PF_T); \
            next_tap[(ss)]++; \
        } \
        if ((next_li) < R->n_layers) { QUEUE_MIX((next_li), (ss)); } \
    } while (0)

    if (R->has_pf64_2) {
        // V8-grade 2-pair Ffn2(xa, xb) pipeline: 2 ANE calls/layer (both M6 ANE clusters balanced!), 0 bubbles!
        uint64_t pair_seq[2] = {0, 0};

        #define DRAIN_MIX_P(li, ss) do { \
            [cb_m[(ss)] waitUntilCompleted]; \
            if (g_prof) pf_gmix += cbGpuUs(cb_m[(ss)]); \
            cb_m[(ss)] = nil; \
            double _tc0 = g_prof ? now_us() : 0.0; \
            memcpy(shm->pf_send_buf, B->m[(ss)].contents, SHM_PF_BYTES); \
            double _tr0 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr0 - _tc0); \
            uint64_t _sm = shmStartExchange64(shm, seq); \
            uint32_t _slm = shmWaitExchange64(shm, _sm); \
            double _tc1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
            add3InPlace((_Float16 *)B->x[(ss)].contents, (const _Float16 *)shm->pf_send_buf, \
                        (const _Float16 *)shm->pf_recv_buf[_slm], TP2_PF_T); \
            shmRelease(shm, _sm); \
            if (g_prof) pf_cpu += (now_us() - _tc1); \
            if (R->pf_gpu_ch[(li)] > 0) { \
                cb_f[(ss)] = [q commandBufferWithUnretainedReferences]; \
                id<MTLComputeCommandEncoder> _ef = [cb_f[(ss)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
                encodeGpuFFNSlicePF64(_ef, P64, &R->L[(li)], R->pf_gpu_ch[(li)], B->x[(ss)], B->f[(ss)]); \
                [_ef endEncoding]; \
                [cb_f[(ss)] commit]; \
            } \
        } while (0)

        #define ENQUEUE_PAIR(li, pidx, sa, sb) do { \
            pair_seq[(pidx)] = aneEnqueuePair(R->ane_bind64_2[0][(li)], (const _Float16 *)B->x[(sa)].contents, \
                                              (const _Float16 *)B->x[(sb)].contents, B->ane_y_tmp[(sa)], B->ane_y_tmp[(sb)], \
                                              R->ane_xa64_2[0], R->ane_xb64_2[0], R->ane_ya64_2[0], R->ane_yb64_2[0], \
                                              R->ane_xst64_2, R->ane_yst64_2, (li)); \
        } while (0)

        #define FINISH_ONE_STREAM(prev_li, ss, next_li) do { \
            if (cb_f[(ss)]) { [cb_f[(ss)] waitUntilCompleted]; if (g_prof) pf_gffn += cbGpuUs(cb_f[(ss)]); cb_f[(ss)] = nil; } \
            double _tc0 = g_prof ? now_us() : 0.0; \
            if (R->pf_gpu_ch[(prev_li)] > 0) sumCompactAndGpuFFN(B->ane_y_tmp[(ss)], (const _Float16 *)B->f[(ss)].contents, (_Float16 *)shm->pf_send_buf, TP2_PF_T); \
            else memcpy(shm->pf_send_buf, B->ane_y_tmp[(ss)], SHM_PF_BYTES); \
            double _tr0 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr0 - _tc0); \
            uint64_t _sf = shmStartExchange64(shm, seq); \
            uint32_t _slf = shmWaitExchange64(shm, _sf); \
            double _tc1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
            add3InPlace((_Float16 *)B->x[(ss)].contents, (const _Float16 *)shm->pf_send_buf, \
                        (const _Float16 *)shm->pf_recv_buf[_slf], TP2_PF_T); \
            shmRelease(shm, _sf); \
            if (g_prof) pf_cpu += (now_us() - _tc1); \
            if (want_taps && next_tap[(ss)] < TP2_NTAPS && (prev_li) == TAP_LAYERS[next_tap[(ss)]]) { \
                captureTapNV((const uint16_t *)B->x[(ss)].contents, taps_base + (size_t)((ss) * TP2_PF_T) * TP2_NTAPS * TP2_HID, \
                             next_tap[(ss)], (int)nvS[(ss)], TP2_PF_T); \
                next_tap[(ss)]++; \
            } \
            if ((next_li) < R->n_layers) { QUEUE_MIX((next_li), (ss)); } \
        } while (0)

        #define COLLECT_PAIR(prev_li, pidx, sa, sb, next_li) do { \
            aneWaitSeq(pair_seq[(pidx)], &pf_ane_busy, &pf_ane_wait); \
            FINISH_ONE_STREAM((prev_li), (sa), (next_li)); \
            FINISH_ONE_STREAM((prev_li), (sb), (next_li)); \
        } while (0)

        for (int i = 0; i < R->n_layers; i++) {
            @autoreleasepool {
                if (i == 0) {
                    QUEUE_MIX(0, 0); QUEUE_MIX(0, 1); QUEUE_MIX(0, 2); QUEUE_MIX(0, 3);
                }
                DRAIN_MIX_P(i, 0);
                DRAIN_MIX_P(i, 1);
                ENQUEUE_PAIR(i, 0, 0, 1);
                if (i > 0) COLLECT_PAIR(i - 1, 1, 2, 3, i);
                DRAIN_MIX_P(i, 2);
                DRAIN_MIX_P(i, 3);
                ENQUEUE_PAIR(i, 1, 2, 3);
                COLLECT_PAIR(i, 0, 0, 1, i + 1);
            }
        }
        COLLECT_PAIR(R->n_layers - 1, 1, 2, 3, R->n_layers);

        #undef DRAIN_MIX_P
        #undef ENQUEUE_PAIR
        #undef FINISH_ONE_STREAM
        #undef COLLECT_PAIR
    } else {
        for (int i = 0; i < R->n_layers; i++) {
            @autoreleasepool {
                if (i == 0) {
                    QUEUE_MIX(0, 0);
                    QUEUE_MIX(0, 1);
                    QUEUE_MIX(0, 2);
                    QUEUE_MIX(0, 3);
                }
                DRAIN_MIX(i, 0);
                if (i > 0) COLLECT_FFN(i - 1, 2, i);
                DRAIN_MIX(i, 1);
                if (i > 0) COLLECT_FFN(i - 1, 3, i);
                DRAIN_MIX(i, 2);
                COLLECT_FFN(i, 0, i + 1);
                DRAIN_MIX(i, 3);
                COLLECT_FFN(i, 1, i + 1);
            }
        }
        COLLECT_FFN(R->n_layers - 1, 2, R->n_layers);
        COLLECT_FFN(R->n_layers - 1, 3, R->n_layers);
    }

    #undef QUEUE_MIX
    #undef DRAIN_MIX
    #undef COLLECT_FFN

    atomic_store_explicit(&g_gpu_busy, 0, memory_order_release);
    double t_lay = now_us();

    if (g_prof) {
        uint64_t cnt = ++g_prof_cnt;
        if (g_prof >= 2 || (cnt & 7u) == 1u) {
            double wl = (t_lay - t0) / 1e3;
            double scale64 = (double)TP2_NLAYERS / (double)R->n_layers;
            printf("PROF R%d PF256(%dL,%uK+%uK/%uK+%uK) p0=%u nv=%u | wall=%.1f ms (64L_eq=%.1f ms, %.0f tok/s) | gpu_mix=%.1f gpu_ffn=%.1f (gpu=%.0f%%) | ane_busy=%.1f ane_wait=%.1f | rdma_wait=%.1f | cpu=%.1f\n",
                   R->rank, R->n_layers, R->pf_ane_gdn / 1024u, R->pf_gpu_gdn / 1024u, R->pf_ane_attn / 1024u, R->pf_gpu_attn / 1024u, req->p0, nv_tot,
                   wl, wl * scale64, (double)nv_tot * 1e3 / fmax(wl * scale64, 0.001),
                   pf_gmix / 1e3, pf_gffn / 1e3, 100.0 * (pf_gmix + pf_gffn) / fmax(t_lay - t0, 1.0),
                   pf_ane_busy / 1e3, pf_ane_wait / 1e3, pf_rdma_wait / 1e3, pf_cpu / 1e3);
            fflush(stdout);
        }
    }

    BestTok best0 = {-1e30f, 0};
    if (want_logits) {
        best0 = runPrefillHead1(R, shm, seq, ctrl, (const _Float16 *)B->x[3].contents, (int)(nvS[3] - 1), TP2_PF_T, "pf256");
    }

    double t_end = now_us();
    if (resp) {
        resp->status = 0;
        resp->T = nv_tot;
        resp->Lmax = R->Lmax;
        resp->reserved = R->has_pf64 ? (TP2_CAP_PF64 | TP2_CAP_PF128 | TP2_CAP_PF256 | TP2_CAP_TOPK_RDMA) : TP2_CAP_TOPK_RDMA;
        resp->argmax[0] = best0.tok;
        resp->maxval[0] = best0.val;
        resp->ms_layers = (float)((t_lay - t0) / 1e3);
        resp->ms_head   = (float)((t_end - t_lay) / 1e3);
        resp->ms_total  = (float)((t_end - t0) / 1e3);
    }
}

// ---- Bubble-Free NPxT128 (NP=3..6, 384..768 tok) / 6xT64 TP2 Prefill (cross-layer GDN/Attn backlog absorption!) ----
static void runPrefill384(id<MTLCommandQueue> q, PipeT *P64, PipeT *P128, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                          Pf256Bufs *B, Tp2CtrlShm *ctrl, const Tp2Req *req, Tp2Resp *resp) {
    kaTouch();
    uint32_t nv_tot = req->count;
    int NP = (int)((nv_tot + 127u) / 128u);
    if (NP < 2) NP = 2;
    if (NP > 6) NP = 6;
    int use128 = (P128 != NULL && g_pf_tgpu == 128 && R->has_pf64_2);
    uint32_t pS[6], nvS[6];
    for (int s = 0; s < 6; s++) {
        pS[s] = req->p0 + (uint32_t)(s * TP2_PF_T);
        nvS[s] = (s < 5) ? TP2_PF_T : (nv_tot - 5u * TP2_PF_T);
    }
    uint32_t pP[6], nvP[6];
    for (int p = 0; p < NP; p++) {
        pP[p] = req->p0 + (uint32_t)(p * 128u);
        nvP[p] = (p < NP - 1) ? 128u : (nv_tot - (uint32_t)(NP - 1) * 128u);
    }
    if (use128) {
        int32_t depths128[128];
        for (int t = 0; t < 128; t++) depths128[t] = t;
        for (int p = 0; p < NP; p++) {
            fillRoPEForDepths((float *)B->cs128[p].contents, pP[p], depths128, 128);
            if (!(req->flags & 4u) && p < 3) {
                copyTwo64To128((const _Float16 *)B->x[2 * p].contents, (const _Float16 *)B->x[2 * p + 1].contents,
                               (_Float16 *)B->x128[p].contents);
            }
        }
    } else {
        int32_t depths64[TP2_PF_T];
        for (int t = 0; t < TP2_PF_T; t++) depths64[t] = t;
        for (int s = 0; s < 6; s++) fillRoPEForDepths((float *)B->cs[s].contents, pS[s], depths64, TP2_PF_T);
    }

    double t0 = now_us();
    double pf_gmix = 0, pf_gffn = 0, pf_ane_busy = 0, pf_ane_wait = 0, pf_rdma_wait = 0, pf_cpu = 0;
    int want_logits = ((req->flags & 1u) != 0);
    int want_taps   = ((req->flags & 2u) != 0) && (R->rank == 0) && (ctrl != NULL);
    const int TAP_LAYERS[TP2_NTAPS] = {5, 19, 33, 47, 61};
    int next_tap[6] = {0, 0, 0, 0, 0, 0};
    uint16_t *taps_base = want_taps ? (uint16_t *)ctrl->xfer : NULL;
    int D = (g_pf_depth >= 1 && g_pf_depth < NP) ? g_pf_depth : (NP >= 3 ? NP - 2 : 1);

    if (use128) {
        // NP-stream T_GPU=128 GPU mixer [+ optional T=128 GPU FFN slice] || NP dedicated-IO Ffn2(xa, xb) ANE slots (0 gap!)
        const size_t HALF_ELEMS = (size_t)TP2_HID * TP2_PF_T;
        const size_t HALF_ANE_X = (size_t)(TP2_HID / 2) * (size_t)R->ane_xst64_2;
        const size_t HALF_ANE_Y = (size_t)(TP2_HID / 2) * (size_t)R->ane_yst64_2;
        _Float16 *xa_p[6], *xb_p[6];
        const _Float16 *ya_p[6], *yb_p[6];
        for (int p = 0; p < NP; p++) {
            xa_p[p] = (_Float16 *)CAI.buf_addr(R->ane_xa64_2[p]);
            xb_p[p] = (_Float16 *)CAI.buf_addr(R->ane_xb64_2[p]);
            ya_p[p] = (const _Float16 *)CAI.buf_addr(R->ane_ya64_2[p]);
            yb_p[p] = (const _Float16 *)CAI.buf_addr(R->ane_yb64_2[p]);
        }
        id<MTLCommandBuffer> cb_m[6] = {nil, nil, nil, nil, nil, nil};
        id<MTLCommandBuffer> cb_f[6] = {nil, nil, nil, nil, nil, nil};
        uint64_t pair_seq[6] = {0, 0, 0, 0, 0, 0};

        #define QMIX128(li, pp) do { \
            cb_m[(pp)] = [q commandBufferWithUnretainedReferences]; \
            id<MTLComputeCommandEncoder> _em = [cb_m[(pp)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
            encodeHalfMixerPF64(_em, P128, &R->L[(li)], R->Lmax, B->x128[(pp)], B->m128[(pp)], B->cs128[(pp)], pP[(pp)], nvP[(pp)]); \
            [_em endEncoding]; [cb_m[(pp)] commit]; \
        } while (0)

        #define DMIX128(li, pp) do { \
            [cb_m[(pp)] waitUntilCompleted]; \
            if (g_prof) pf_gmix += cbGpuUs(cb_m[(pp)]); \
            cb_m[(pp)] = nil; \
            const _Float16 *_mp = (const _Float16 *)B->m128[(pp)].contents; \
            _Float16 *_xp = (_Float16 *)B->x128[(pp)].contents; \
            double _tc0 = g_prof ? now_us() : 0.0; \
            memcpy(shm->pf_send_buf, _mp, SHM_PF_BYTES); \
            double _tr0 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr0 - _tc0); \
            uint64_t _s0 = shmStartExchange64(shm, seq); \
            uint32_t _sl0 = shmWaitExchange64(shm, _s0); \
            double _tc1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
            add3AndPackPair128Half(_xp, _mp, (const _Float16 *)shm->pf_recv_buf[_sl0], \
                                   xa_p[(pp)], xb_p[(pp)], R->ane_xst64_2); \
            shmRelease(shm, _s0); \
            memcpy(shm->pf_send_buf, _mp + HALF_ELEMS, SHM_PF_BYTES); \
            double _tr1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr1 - _tc1); \
            uint64_t _s1 = shmStartExchange64(shm, seq); \
            uint32_t _sl1 = shmWaitExchange64(shm, _s1); \
            double _tc2 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc2 - _tr1); \
            add3AndPackPair128Half(_xp + HALF_ELEMS, _mp + HALF_ELEMS, (const _Float16 *)shm->pf_recv_buf[_sl1], \
                                   xa_p[(pp)] + HALF_ANE_X, xb_p[(pp)] + HALF_ANE_X, R->ane_xst64_2); \
            shmRelease(shm, _s1); \
            if (g_prof) pf_cpu += (now_us() - _tc2); \
        } while (0)

        #define EPAIR128(li, pp) do { \
            pair_seq[(pp)] = aneEnqueuePrepacked(R->ane_bind64_2[(pp)][(li)], (li)); \
            if (R->pf_gpu_ch[(li)] > 0) { \
                cb_f[(pp)] = [q commandBufferWithUnretainedReferences]; \
                id<MTLComputeCommandEncoder> _ef = [cb_f[(pp)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
                encodeGpuFFNSlicePF64(_ef, P128, &R->L[(li)], R->pf_gpu_ch[(li)], B->x128[(pp)], B->f128[(pp)]); \
                [_ef endEncoding]; [cb_f[(pp)] commit]; \
            } \
        } while (0)

        #define CPAIR128(prev_li, pp, next_li) do { \
            aneWaitSeq(pair_seq[(pp)], &pf_ane_busy, &pf_ane_wait); \
            if (cb_f[(pp)]) { \
                [cb_f[(pp)] waitUntilCompleted]; \
                if (g_prof) pf_gffn += cbGpuUs(cb_f[(pp)]); \
                cb_f[(pp)] = nil; \
            } \
            const _Float16 *_fg = (R->pf_gpu_ch[(prev_li)] > 0) ? (const _Float16 *)B->f128[(pp)].contents : NULL; \
            _Float16 *_xp = (_Float16 *)B->x128[(pp)].contents; \
            double _tc0 = g_prof ? now_us() : 0.0; \
            packAnePairToSendHalf(ya_p[(pp)], yb_p[(pp)], R->ane_yst64_2, _fg, (_Float16 *)shm->pf_send_buf); \
            double _tr0 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr0 - _tc0); \
            uint64_t _s0 = shmStartExchange64(shm, seq); \
            uint32_t _sl0 = shmWaitExchange64(shm, _s0); \
            double _tc1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
            add3InPlace(_xp, (const _Float16 *)shm->pf_send_buf, (const _Float16 *)shm->pf_recv_buf[_sl0], TP2_PF_T); \
            shmRelease(shm, _s0); \
            packAnePairToSendHalf(ya_p[(pp)] + HALF_ANE_Y, yb_p[(pp)] + HALF_ANE_Y, R->ane_yst64_2, \
                                  _fg ? (_fg + HALF_ELEMS) : NULL, (_Float16 *)shm->pf_send_buf); \
            double _tr1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr1 - _tc1); \
            uint64_t _s1 = shmStartExchange64(shm, seq); \
            uint32_t _sl1 = shmWaitExchange64(shm, _s1); \
            double _tc2 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc2 - _tr1); \
            add3InPlace(_xp + HALF_ELEMS, (const _Float16 *)shm->pf_send_buf, (const _Float16 *)shm->pf_recv_buf[_sl1], TP2_PF_T); \
            shmRelease(shm, _s1); \
            if (g_prof) pf_cpu += (now_us() - _tc2); \
            if (want_taps && next_tap[(pp)] < TP2_NTAPS && (prev_li) == TAP_LAYERS[next_tap[(pp)]]) { \
                captureTapNV((const uint16_t *)_xp, taps_base + (size_t)((pp) * 128u) * TP2_NTAPS * TP2_HID, \
                             next_tap[(pp)], (int)nvP[(pp)], 128); \
                next_tap[(pp)]++; \
            } \
            if ((next_li) < R->n_layers) { QMIX128((next_li), (pp)); } \
        } while (0)

        int total_steps = R->n_layers * NP;
        for (int p = 0; p < NP; p++) { QMIX128(0, p); }
        for (int step = 0; step < total_steps; step++) {
            @autoreleasepool {
                int i = step / NP, pp = step % NP;
                DMIX128(i, pp);
                EPAIR128(i, pp);
                if (step >= D) {
                    int ps = step - D;
                    int pi = ps / NP, ppp = ps % NP;
                    CPAIR128(pi, ppp, pi + 1);
                }
            }
        }
        for (int ps = total_steps - D; ps < total_steps; ps++) {
            @autoreleasepool {
                int pi = ps / NP, ppp = ps % NP;
                CPAIR128(pi, ppp, R->n_layers);
            }
        }

        #undef QMIX128
        #undef DMIX128
        #undef EPAIR128
        #undef CPAIR128
    } else {
        id<MTLCommandBuffer> cb_m[6] = {nil, nil, nil, nil, nil, nil};
        id<MTLCommandBuffer> cb_f[6] = {nil, nil, nil, nil, nil, nil};
        uint64_t pair_seq[3] = {0, 0, 0};
        uint64_t ane_seq[6] = {0, 0, 0, 0, 0, 0};

        #define QMIX3(li, ss) do { \
            cb_m[(ss)] = [q commandBufferWithUnretainedReferences]; \
            id<MTLComputeCommandEncoder> _em = [cb_m[(ss)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
            encodeHalfMixerPF64(_em, P64, &R->L[(li)], R->Lmax, B->x[(ss)], B->m[(ss)], B->cs[(ss)], pS[(ss)], nvS[(ss)]); \
            [_em endEncoding]; \
            [cb_m[(ss)] commit]; \
        } while (0)

        #define DMIX_PAIR3(li, sa, sb) do { \
            [cb_m[(sa)] waitUntilCompleted]; \
            if (g_prof) pf_gmix += cbGpuUs(cb_m[(sa)]); \
            cb_m[(sa)] = nil; \
            double _tc0 = g_prof ? now_us() : 0.0; \
            memcpy(shm->pf_send_buf, B->m[(sa)].contents, SHM_PF_BYTES); \
            double _tr0 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr0 - _tc0); \
            uint64_t _sma = shmStartExchange64(shm, seq); \
            [cb_m[(sb)] waitUntilCompleted]; \
            if (g_prof) pf_gmix += cbGpuUs(cb_m[(sb)]); \
            cb_m[(sb)] = nil; \
            uint32_t _slma = shmWaitExchange64(shm, _sma); \
            double _tc1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
            add3InPlace((_Float16 *)B->x[(sa)].contents, (const _Float16 *)B->m[(sa)].contents, \
                        (const _Float16 *)shm->pf_recv_buf[_slma], TP2_PF_T); \
            shmRelease(shm, _sma); \
            memcpy(shm->pf_send_buf, B->m[(sb)].contents, SHM_PF_BYTES); \
            double _tr1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr1 - _tc1); \
            uint64_t _smb = shmStartExchange64(shm, seq); \
            if (!R->has_pf64_2) { \
                ane_seq[(sa)] = aneEnqueue(pf64Bind(R, (li)), (const _Float16 *)B->x[(sa)].contents, B->ane_y_tmp[(sa)], \
                                           pf64XBuf(R, (li)), pf64YBuf(R, (li)), pf64Xst(R, (li)), pf64Yst(R, (li)), (li)); \
            } \
            if (R->pf_gpu_ch[(li)] > 0) { \
                cb_f[(sa)] = [q commandBufferWithUnretainedReferences]; \
                id<MTLComputeCommandEncoder> _ef = [cb_f[(sa)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
                encodeGpuFFNSlicePF64(_ef, P64, &R->L[(li)], R->pf_gpu_ch[(li)], B->x[(sa)], B->f[(sa)]); \
                [_ef endEncoding]; [cb_f[(sa)] commit]; \
            } \
            uint32_t _slmb = shmWaitExchange64(shm, _smb); \
            double _tc2 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc2 - _tr1); \
            add3InPlace((_Float16 *)B->x[(sb)].contents, (const _Float16 *)B->m[(sb)].contents, \
                        (const _Float16 *)shm->pf_recv_buf[_slmb], TP2_PF_T); \
            shmRelease(shm, _smb); \
            if (g_prof) pf_cpu += (now_us() - _tc2); \
            if (!R->has_pf64_2) { \
                ane_seq[(sb)] = aneEnqueue(pf64Bind(R, (li)), (const _Float16 *)B->x[(sb)].contents, B->ane_y_tmp[(sb)], \
                                           pf64XBuf(R, (li)), pf64YBuf(R, (li)), pf64Xst(R, (li)), pf64Yst(R, (li)), (li)); \
            } \
            if (R->pf_gpu_ch[(li)] > 0) { \
                cb_f[(sb)] = [q commandBufferWithUnretainedReferences]; \
                id<MTLComputeCommandEncoder> _ef = [cb_f[(sb)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
                encodeGpuFFNSlicePF64(_ef, P64, &R->L[(li)], R->pf_gpu_ch[(li)], B->x[(sb)], B->f[(sb)]); \
                [_ef endEncoding]; [cb_f[(sb)] commit]; \
            } \
        } while (0)

        #define EPAIR3(li, pidx, sa, sb) do { \
            if (R->has_pf64_2) { \
                pair_seq[(pidx)] = aneEnqueuePair(R->ane_bind64_2[0][(li)], (const _Float16 *)B->x[(sa)].contents, \
                                                  (const _Float16 *)B->x[(sb)].contents, B->ane_y_tmp[(sa)], B->ane_y_tmp[(sb)], \
                                                  R->ane_xa64_2[0], R->ane_xb64_2[0], R->ane_ya64_2[0], R->ane_yb64_2[0], \
                                                  R->ane_xst64_2, R->ane_yst64_2, (li)); \
            } \
        } while (0)

        #define CPAIR3(prev_li, pidx, sa, sb, next_li) do { \
            if (R->has_pf64_2) aneWaitSeq(pair_seq[(pidx)], &pf_ane_busy, &pf_ane_wait); \
            else aneWaitSeq(ane_seq[(sa)], &pf_ane_busy, &pf_ane_wait); \
            if (cb_f[(sa)]) { [cb_f[(sa)] waitUntilCompleted]; if (g_prof) pf_gffn += cbGpuUs(cb_f[(sa)]); cb_f[(sa)] = nil; } \
            double _tc0 = g_prof ? now_us() : 0.0; \
            if (R->pf_gpu_ch[(prev_li)] > 0) sumCompactAndGpuFFN(B->ane_y_tmp[(sa)], (const _Float16 *)B->f[(sa)].contents, (_Float16 *)shm->pf_send_buf, TP2_PF_T); \
            else memcpy(shm->pf_send_buf, B->ane_y_tmp[(sa)], SHM_PF_BYTES); \
            double _tr0 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr0 - _tc0); \
            uint64_t _sfa = shmStartExchange64(shm, seq); \
            if (!R->has_pf64_2) aneWaitSeq(ane_seq[(sb)], &pf_ane_busy, &pf_ane_wait); \
            if (cb_f[(sb)]) { [cb_f[(sb)] waitUntilCompleted]; if (g_prof) pf_gffn += cbGpuUs(cb_f[(sb)]); cb_f[(sb)] = nil; } \
            uint32_t _slfa = shmWaitExchange64(shm, _sfa); \
            double _tc1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
            add3InPlace((_Float16 *)B->x[(sa)].contents, (const _Float16 *)shm->pf_send_buf, \
                        (const _Float16 *)shm->pf_recv_buf[_slfa], TP2_PF_T); \
            shmRelease(shm, _sfa); \
            if ((next_li) < R->n_layers) { QMIX3((next_li), (sa)); } \
            if (R->pf_gpu_ch[(prev_li)] > 0) sumCompactAndGpuFFN(B->ane_y_tmp[(sb)], (const _Float16 *)B->f[(sb)].contents, (_Float16 *)shm->pf_send_buf, TP2_PF_T); \
            else memcpy(shm->pf_send_buf, B->ane_y_tmp[(sb)], SHM_PF_BYTES); \
            double _tr1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr1 - _tc1); \
            uint64_t _sfb = shmStartExchange64(shm, seq); \
            uint32_t _slfb = shmWaitExchange64(shm, _sfb); \
            double _tc2 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc2 - _tr1); \
            add3InPlace((_Float16 *)B->x[(sb)].contents, (const _Float16 *)shm->pf_send_buf, \
                        (const _Float16 *)shm->pf_recv_buf[_slfb], TP2_PF_T); \
            shmRelease(shm, _sfb); \
            if (g_prof) pf_cpu += (now_us() - _tc2); \
            if ((next_li) < R->n_layers) { QMIX3((next_li), (sb)); } \
        } while (0)

        for (int i = 0; i < R->n_layers; i++) {
            @autoreleasepool {
                if (i == 0) {
                    QMIX3(0, 0); QMIX3(0, 1); QMIX3(0, 2); QMIX3(0, 3); QMIX3(0, 4); QMIX3(0, 5);
                }
                DMIX_PAIR3(i, 0, 1); EPAIR3(i, 0, 0, 1);
                if (i > 0) CPAIR3(i - 1, 2, 4, 5, i);
                DMIX_PAIR3(i, 2, 3); EPAIR3(i, 1, 2, 3);
                CPAIR3(i, 0, 0, 1, i + 1);
                DMIX_PAIR3(i, 4, 5); EPAIR3(i, 2, 4, 5);
                CPAIR3(i, 1, 2, 3, i + 1);
            }
        }
        CPAIR3(R->n_layers - 1, 2, 4, 5, R->n_layers);

        #undef QMIX3
        #undef DMIX_PAIR3
        #undef EPAIR3
        #undef CPAIR3
    }

    atomic_store_explicit(&g_gpu_busy, 0, memory_order_release);
    double t_lay = now_us();
    if (g_prof) {
        uint64_t cnt = ++g_prof_cnt;
        if (g_prof >= 2 || (cnt & 7u) == 1u) {
            double wl = (t_lay - t0) / 1e3;
            double scale64 = (double)TP2_NLAYERS / (double)R->n_layers;
            printf("PROF R%d PF%u%s(%dL,D=%d,%uK+%uK/%uK+%uK) p0=%u nv=%u | wall=%.1f ms (64L_eq=%.1f ms, %.0f tok/s) | gpu_mix=%.1f gpu_ffn=%.1f (gpu=%.0f%%) | ane_busy=%.1f ane_wait=%.1f | rdma_wait=%.1f | cpu=%.1f\n",
                   R->rank, nv_tot, use128 ? "_G128" : "", R->n_layers, D, R->pf_ane_gdn / 1024u, R->pf_gpu_gdn / 1024u, R->pf_ane_attn / 1024u, R->pf_gpu_attn / 1024u, req->p0, nv_tot,
                   wl, wl * scale64, (double)nv_tot * 1e3 / fmax(wl * scale64, 0.001),
                   pf_gmix / 1e3, pf_gffn / 1e3, 100.0 * (pf_gmix + pf_gffn) / fmax(t_lay - t0, 1.0),
                   pf_ane_busy / 1e3, pf_ane_wait / 1e3, pf_rdma_wait / 1e3, pf_cpu / 1e3);
            fflush(stdout);
        }
    }

    BestTok best0 = {-1e30f, 0};
    if (want_logits) {
        if (use128) {
            best0 = runPrefillHead1(R, shm, seq, ctrl, (const _Float16 *)B->x128[NP - 1].contents, (int)(nvP[NP - 1] - 1), 128, "pf384");
        } else {
            best0 = runPrefillHead1(R, shm, seq, ctrl, (const _Float16 *)B->x[5].contents, (int)(nvS[5] - 1), TP2_PF_T, "pf384");
        }
    }

    double t_end = now_us();
    if (resp) {
        resp->status = 0;
        resp->T = nv_tot;
        resp->Lmax = R->Lmax;
        resp->reserved = R->has_pf64 ? (TP2_CAP_PF64 | TP2_CAP_PF128 | TP2_CAP_PF256 | TP2_CAP_PF384 | TP2_CAP_TOPK_RDMA) : TP2_CAP_TOPK_RDMA;
        resp->argmax[0] = best0.tok;
        resp->maxval[0] = best0.val;
        resp->ms_layers = (float)((t_lay - t0) / 1e3);
        resp->ms_head   = (float)((t_end - t_lay) / 1e3);
        resp->ms_total  = (float)((t_end - t0) / 1e3);
    }
}

// ---- Bubble-Free NP4xT256 + Ffn4 (NP4=2..4, 257..1024 tok) TP2 Prefill (1.32x faster cold LUT4 + halved ANE DRAM!) ----
static void runPrefill1024(id<MTLCommandQueue> q, PipeT *P256, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                           Pf256Bufs *B, Tp2CtrlShm *ctrl, const Tp2Req *req, Tp2Resp *resp) {
    kaTouch();
    uint32_t nv_tot = req->count;
    int NP4 = (int)((nv_tot + 255u) / 256u);
    if (NP4 < 2) NP4 = 2;
    if (NP4 > 4) NP4 = 4;
    uint32_t pP[4], nvP[4];
    int32_t depths256[256];
    for (int t = 0; t < 256; t++) depths256[t] = t;
    for (int p = 0; p < NP4; p++) {
        pP[p] = req->p0 + (uint32_t)(p * 256u);
        nvP[p] = (p < NP4 - 1) ? 256u : (nv_tot - (uint32_t)(NP4 - 1) * 256u);
        fillRoPEForDepths((float *)B->cs256[p].contents, pP[p], depths256, 256);
    }

    double t0 = now_us();
    double pf_gmix = 0, pf_gffn = 0, pf_ane_busy = 0, pf_ane_wait = 0, pf_rdma_wait = 0, pf_cpu = 0;
    int want_logits = ((req->flags & 1u) != 0);
    int want_taps   = ((req->flags & 2u) != 0) && (R->rank == 0) && (ctrl != NULL);
    const int TAP_LAYERS[TP2_NTAPS] = {5, 19, 33, 47, 61};
    int next_tap[4] = {0, 0, 0, 0};
    uint16_t *taps_base = want_taps ? (uint16_t *)ctrl->xfer : NULL;
    int D = (g_pf_depth >= 1 && g_pf_depth < NP4) ? g_pf_depth : (NP4 >= 3 ? NP4 - 2 : 1);

    const size_t QTR_ELEMS = (size_t)(TP2_HID / 4) * 256u;            // 1280 * 256 = 327,680 f16 = 640 KB = SHM_PF_BYTES!
    const size_t QTR_ANE_X = (size_t)(TP2_HID / 4) * (size_t)R->ane_xst64_4;
    const size_t QTR_ANE_Y = (size_t)(TP2_HID / 4) * (size_t)R->ane_yst64_4;
    _Float16 *xp_ane[4][4];
    const _Float16 *yp_ane[4][4];
    for (int p = 0; p < NP4; p++) {
        for (int k = 0; k < 4; k++) {
            xp_ane[p][k] = (_Float16 *)CAI.buf_addr(R->ane_x64_4[p][k]);
            yp_ane[p][k] = (const _Float16 *)CAI.buf_addr(R->ane_y64_4[p][k]);
        }
    }
    id<MTLCommandBuffer> cb_m[4] = {nil, nil, nil, nil};
    id<MTLCommandBuffer> cb_f[4] = {nil, nil, nil, nil};
    uint64_t quad_seq[4] = {0, 0, 0, 0};
    dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    #define QMIX256(li, pp) do { \
        cb_m[(pp)] = [q commandBufferWithUnretainedReferences]; \
        id<MTLComputeCommandEncoder> _em = [cb_m[(pp)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
        encodeHalfMixerPF64(_em, P256, &R->L[(li)], R->Lmax, B->x256[(pp)], B->m256[(pp)], B->cs256[(pp)], pP[(pp)], nvP[(pp)]); \
        [_em endEncoding]; [cb_m[(pp)] commit]; \
    } while (0)

    #define DMIX256(li, pp) do { \
        [cb_m[(pp)] waitUntilCompleted]; \
        if (g_prof) pf_gmix += cbGpuUs(cb_m[(pp)]); \
        cb_m[(pp)] = nil; \
        const _Float16 *_mp = (const _Float16 *)B->m256[(pp)].contents; \
        _Float16 *_xp = (_Float16 *)B->x256[(pp)].contents; \
        _Float16 *_x0 = xp_ane[(pp)][0], *_x1 = xp_ane[(pp)][1], *_x2 = xp_ane[(pp)][2], *_x3 = xp_ane[(pp)][3]; \
        int64_t _xst = R->ane_xst64_4; \
        double _tc0 = g_prof ? now_us() : 0.0; \
        memcpy(shm->pf_send_buf, _mp, SHM_PF256_BYTES); \
        double _tr0 = g_prof ? now_us() : 0.0; \
        if (g_prof) pf_cpu += (_tr0 - _tc0); \
        uint64_t _sq = shmExchange256(shm, seq); \
        double _tc1 = g_prof ? now_us() : 0.0; \
        if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
        const _Float16 *_rp = (const _Float16 *)shm->pf256_recv_buf; \
        dispatch_apply(4, par_q, ^(size_t _qq) { \
            size_t _eo = _qq * QTR_ELEMS; \
            size_t _ao = _qq * QTR_ANE_X; \
            add3AndPackQuad256Quarter(_xp + _eo, _mp + _eo, _rp + _eo, \
                                      _x0 + _ao, _x1 + _ao, _x2 + _ao, _x3 + _ao, _xst); \
        }); \
        shmRelease(shm, _sq); \
        if (g_prof) pf_cpu += (now_us() - _tc1); \
    } while (0)

    #define EQUAD256(li, pp) do { \
        quad_seq[(pp)] = aneEnqueuePrepacked(R->ane_bind64_4[(pp)][(li)], (li)); \
        if (R->pf_gpu_ch[(li)] > 0) { \
            cb_f[(pp)] = [q commandBufferWithUnretainedReferences]; \
            id<MTLComputeCommandEncoder> _ef = [cb_f[(pp)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
            encodeGpuFFNSlicePF64(_ef, P256, &R->L[(li)], R->pf_gpu_ch[(li)], B->x256[(pp)], B->f256[(pp)]); \
            [_ef endEncoding]; [cb_f[(pp)] commit]; \
        } \
    } while (0)

    #define CQUAD256(prev_li, pp, next_li) do { \
        aneWaitSeq(quad_seq[(pp)], &pf_ane_busy, &pf_ane_wait); \
        if (cb_f[(pp)]) { \
            [cb_f[(pp)] waitUntilCompleted]; \
            if (g_prof) pf_gffn += cbGpuUs(cb_f[(pp)]); \
            cb_f[(pp)] = nil; \
        } \
        const _Float16 *_fg = (R->pf_gpu_ch[(prev_li)] > 0) ? (const _Float16 *)B->f256[(pp)].contents : NULL; \
        _Float16 *_xp = (_Float16 *)B->x256[(pp)].contents; \
        const _Float16 *_y0 = yp_ane[(pp)][0], *_y1 = yp_ane[(pp)][1], *_y2 = yp_ane[(pp)][2], *_y3 = yp_ane[(pp)][3]; \
        int64_t _yst = R->ane_yst64_4; \
        _Float16 *_sb = (_Float16 *)shm->pf_send_buf; \
        double _tc0 = g_prof ? now_us() : 0.0; \
        dispatch_apply(4, par_q, ^(size_t _qq) { \
            size_t _ao = _qq * QTR_ANE_Y; \
            size_t _eo = _qq * QTR_ELEMS; \
            packAneQuadToSendQuarter(_y0 + _ao, _y1 + _ao, _y2 + _ao, _y3 + _ao, \
                                     _yst, _fg ? (_fg + _eo) : NULL, _sb + _eo); \
        }); \
        double _tr0 = g_prof ? now_us() : 0.0; \
        if (g_prof) pf_cpu += (_tr0 - _tc0); \
        uint64_t _sq = shmExchange256(shm, seq); \
        double _tc1 = g_prof ? now_us() : 0.0; \
        if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
        const _Float16 *_rp = (const _Float16 *)shm->pf256_recv_buf; \
        dispatch_apply(4, par_q, ^(size_t _qq) { \
            size_t _eo = _qq * QTR_ELEMS; \
            add3InPlace(_xp + _eo, _sb + _eo, _rp + _eo, TP2_PF_T); \
        }); \
        shmRelease(shm, _sq); \
        if (g_prof) pf_cpu += (now_us() - _tc1); \
        if (want_taps && next_tap[(pp)] < TP2_NTAPS && (prev_li) == TAP_LAYERS[next_tap[(pp)]]) { \
            captureTapNV((const uint16_t *)_xp, taps_base + (size_t)((pp) * 256u) * TP2_NTAPS * TP2_HID, \
                         next_tap[(pp)], (int)nvP[(pp)], 256); \
            next_tap[(pp)]++; \
        } \
        if ((next_li) < R->n_layers) { QMIX256((next_li), (pp)); } \
    } while (0)

    int total_steps = R->n_layers * NP4;
    for (int p = 0; p < NP4; p++) { QMIX256(0, p); }
    for (int step = 0; step < total_steps; step++) {
        @autoreleasepool {
            int i = step / NP4, pp = step % NP4;
            DMIX256(i, pp);
            EQUAD256(i, pp);
            if (step >= D) {
                int ps = step - D;
                int pi = ps / NP4, ppp = ps % NP4;
                CQUAD256(pi, ppp, pi + 1);
            }
        }
    }
    for (int ps = total_steps - D; ps < total_steps; ps++) {
        @autoreleasepool {
            int pi = ps / NP4, ppp = ps % NP4;
            CQUAD256(pi, ppp, R->n_layers);
        }
    }

    #undef QMIX256
    #undef DMIX256
    #undef EQUAD256
    #undef CQUAD256

    atomic_store_explicit(&g_gpu_busy, 0, memory_order_release);
    double t_lay = now_us();
    if (g_prof) {
        uint64_t cnt = ++g_prof_cnt;
        if (g_prof >= 2 || (cnt & 7u) == 1u) {
            double wl = (t_lay - t0) / 1e3;
            double scale64 = (double)TP2_NLAYERS / (double)R->n_layers;
            printf("PROF R%d PF%u_G256_F4(%dL,D=%d,%uK+%uK/%uK+%uK) p0=%u nv=%u | wall=%.1f ms (64L_eq=%.1f ms, %.0f tok/s) | gpu_mix=%.1f gpu_ffn=%.1f (gpu=%.0f%%) | ane_busy=%.1f ane_wait=%.1f | rdma_wait=%.1f | cpu=%.1f\n",
                   R->rank, nv_tot, R->n_layers, D, R->pf_ane_gdn / 1024u, R->pf_gpu_gdn / 1024u, R->pf_ane_attn / 1024u, R->pf_gpu_attn / 1024u, req->p0, nv_tot,
                   wl, wl * scale64, (double)nv_tot * 1e3 / fmax(wl * scale64, 0.001),
                   pf_gmix / 1e3, pf_gffn / 1e3, 100.0 * (pf_gmix + pf_gffn) / fmax(t_lay - t0, 1.0),
                   pf_ane_busy / 1e3, pf_ane_wait / 1e3, pf_rdma_wait / 1e3, pf_cpu / 1e3);
            fflush(stdout);
        }
    }

    BestTok best0 = {-1e30f, 0};
    if (want_logits) {
        best0 = runPrefillHead1(R, shm, seq, ctrl, (const _Float16 *)B->x256[NP4 - 1].contents, (int)(nvP[NP4 - 1] - 1), 256, "pf1024");
    }

    double t_end = now_us();
    if (resp) {
        resp->status = 0;
        resp->T = nv_tot;
        resp->Lmax = R->Lmax;
        resp->reserved = R->has_pf64 ? (TP2_CAP_PF64 | TP2_CAP_PF128 | TP2_CAP_PF256 | TP2_CAP_PF1024 | TP2_CAP_TOPK_RDMA) : TP2_CAP_TOPK_RDMA;
        resp->argmax[0] = best0.tok;
        resp->maxval[0] = best0.val;
        resp->ms_layers = (float)((t_lay - t0) / 1e3);
        resp->ms_head   = (float)((t_end - t_lay) / 1e3);
        resp->ms_total  = (float)((t_end - t0) / 1e3);
    }
}

// Dedicated Rank 0 staging buffer for taps across layer-sliced runPrefill2048 calls (avoids clobbering ctrl->xfer during interleaved decode)
static uint16_t *g_pf_slice_taps = NULL;
static size_t g_pf_slice_taps_cap = 0;

// ---- NP8 x T_GPU=512 + Zero-Pack 1-IO Ffn8 Cross-Layer Pipelined TP2 Prefill (NP8=2..8 -> 513..4096 tok!) ---------
// 4096 = 1x4096 (NP8=8, D=4!), 3335 = 1x3335 (NP8=7, D=3!), 1.51x faster cold LUT4, zero-copy x512 & zero-copy emb!
// Optional layer slicing via req->layer = (layer_start & 0xFF) | ((layer_end & 0xFF) << 8) (0 = full 0..n_layers):
// allows active decode slots to interleave between ~275 ms layer slices with 0 prefill throughput loss!
static void runPrefill2048(id<MTLCommandQueue> q, PipeT *P512, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                           Pf256Bufs *B, Tp2CtrlShm *ctrl, const Tp2Req *req, Tp2Resp *resp) {
    kaTouch();
    uint32_t nv_tot = req->count;
    int NP8 = (int)((nv_tot + 511u) / 512u);
    if (NP8 < 2) NP8 = 2;
    if (NP8 > 8) NP8 = 8;
    int layer_start = (int)(req->layer & 0xFFu);
    int layer_end   = (int)((req->layer >> 8) & 0xFFu);
    if (layer_end == 0 || layer_end > R->n_layers) layer_end = R->n_layers;
    if (layer_start < 0) layer_start = 0;
    if (layer_start >= layer_end) layer_start = 0;
    int is_sliced = (layer_start > 0 || layer_end < R->n_layers);
    int n_slice = layer_end - layer_start;
    uint32_t pP[8], nvP[8];
    int32_t depths512[512];
    for (int t = 0; t < 512; t++) depths512[t] = t;
    for (int p = 0; p < NP8; p++) {
        pP[p] = req->p0 + (uint32_t)(p * 512u);
        nvP[p] = (p < NP8 - 1) ? 512u : (nv_tot - (uint32_t)(NP8 - 1) * 512u);
        fillRoPEForDepths((float *)B->cs512[p].contents, pP[p], depths512, 512);
    }

    double t0 = now_us();
    double pf_gmix = 0, pf_gffn = 0, pf_ane_busy = 0, pf_ane_wait = 0, pf_rdma_wait = 0, pf_cpu = 0;
    int want_logits = ((req->flags & 1u) != 0) && (layer_end == R->n_layers);
    int want_taps   = ((req->flags & 2u) != 0) && (R->rank == 0) && (ctrl != NULL) && (nv_tot <= 4096u);
    const int TAP_LAYERS[TP2_NTAPS] = {5, 19, 33, 47, 61};
    uint16_t *taps_base = NULL;
    if (want_taps) {
        if (is_sliced) {
            size_t need_b = (size_t)nv_tot * TP2_NTAPS * TP2_HID * sizeof(uint16_t);
            if (need_b > g_pf_slice_taps_cap) {
                free(g_pf_slice_taps);
                g_pf_slice_taps = (uint16_t *)malloc(need_b);
                g_pf_slice_taps_cap = g_pf_slice_taps ? need_b : 0;
            }
            taps_base = g_pf_slice_taps;
        } else {
            taps_base = (uint16_t *)ctrl->xfer;
        }
    }
    int D = (g_pf_depth >= 1 && g_pf_depth < NP8) ? g_pf_depth : ((NP8 >= 8) ? 4 : ((NP8 >= 6) ? 3 : ((NP8 >= 4) ? 2 : 1)));
    int total_steps = n_slice * NP8;
    if (D > total_steps) D = total_steps;

    const size_t HALF_CH = TP2_HID / 2;                              // 2560 ch
    const size_t HALF_ELEMS = HALF_CH * 512u;                        // 2560 * 512 f16 = 2.56 MB = SHM_PF256_BYTES!
    const size_t SL_CH = HALF_CH / 4u;                               // 640 ch per GCD slice
    const size_t SL_ELEMS = SL_CH * 512u;                            // 640 * 512 f16 = 640 KB
    const size_t SL_Q6_BLKS = SL_ELEMS / 32u;                        // 10,240 blocks of 32 elems per GCD slice
    const size_t SL_Q6_BYTES = SL_Q6_BLKS * 26u;                     // 266,240 B per GCD slice (64-byte aligned!)
    const uint32_t PF_Q6_HALF_RDMA = (uint32_t)(2u * SHM_PF_BYTES);  // 1,310,720 B = 2 chunks (exact 2x less RDMA!)
    const int use_pf_q6 = g_pf_q6;
    const size_t SL_ANE_X = SL_CH * (size_t)R->ane_xst64_8;
    const size_t SL_ANE_Y = SL_CH * (size_t)R->ane_yst64_8;
    _Float16 *xp_ane[8];
    const _Float16 *yp_ane[8];
    for (int p = 0; p < NP8; p++) {
        xp_ane[p] = (_Float16 *)CAI.buf_addr(R->ane_x64_8[p]);
        yp_ane[p] = (const _Float16 *)CAI.buf_addr(R->ane_y64_8[p]);
    }
    id<MTLCommandBuffer> cb_m[8] = {nil, nil, nil, nil, nil, nil, nil, nil};
    id<MTLCommandBuffer> cb_f[8] = {nil, nil, nil, nil, nil, nil, nil, nil};
    uint64_t oct_seq[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    #define QMIX512(li, pp) do { \
        cb_m[(pp)] = [q commandBufferWithUnretainedReferences]; \
        id<MTLComputeCommandEncoder> _em = [cb_m[(pp)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
        encodeHalfMixerPF64(_em, P512, &R->L[(li)], R->Lmax, B->x512[(pp)], B->m512[(pp)], B->cs512[(pp)], pP[(pp)], nvP[(pp)]); \
        [_em endEncoding]; [cb_m[(pp)] commit]; \
    } while (0)

    #define DMIX512(li, pp) do { \
        [cb_m[(pp)] waitUntilCompleted]; \
        if (g_prof) pf_gmix += cbGpuUs(cb_m[(pp)]); \
        cb_m[(pp)] = nil; \
        const _Float16 *_mp = (const _Float16 *)B->m512[(pp)].contents; \
        _Float16 *_xp = (_Float16 *)B->x512[(pp)].contents; \
        _Float16 *_ax = xp_ane[(pp)]; \
        int64_t _xst = R->ane_xst64_8; \
        double _tc0 = g_prof ? now_us() : 0.0; \
        if (use_pf_q6) { \
            uint8_t *_qsb = shm->pf_send_buf; \
            dispatch_apply(4, par_q, ^(size_t _sl) { \
                quantQ6_512Slice(_mp + _sl * SL_ELEMS, _qsb + _sl * SL_Q6_BYTES, SL_Q6_BLKS); \
            }); \
            double _tr0 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr0 - _tc0); \
            uint64_t _sq0 = shmStartExchange256BufBytes(shm, seq, 0u, PF_Q6_HALF_RDMA); \
            shmWaitExchange256(shm, _sq0); \
            shmRelease(shm, _sq0); \
            double _tc1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
            dispatch_apply(4, par_q, ^(size_t _sl) { \
                quantQ6_512Slice(_mp + HALF_ELEMS + _sl * SL_ELEMS, _qsb + _sl * SL_Q6_BYTES, SL_Q6_BLKS); \
            }); \
            uint64_t _sq1 = shmStartExchange256BufBytes(shm, seq, 1u, PF_Q6_HALF_RDMA); \
            const uint8_t *_rp0 = shm->pf256_recv_buf; \
            dispatch_apply(4, par_q, ^(size_t _sl) { \
                size_t _eo = _sl * SL_ELEMS; \
                size_t _ao = _sl * SL_ANE_X; \
                add3AndCopy512SliceQ6(_xp + _eo, _mp + _eo, _rp0 + _sl * SL_Q6_BYTES, _ax + _ao, _xst, (int)SL_CH); \
            }); \
            double _tr1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr1 - _tc1); \
            shmWaitExchange256(shm, _sq1); \
            double _tc2 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc2 - _tr1); \
            const uint8_t *_rp1 = shm->pf256_recv_buf2; \
            size_t _aho1 = HALF_CH * (size_t)_xst; \
            dispatch_apply(4, par_q, ^(size_t _sl) { \
                size_t _eo = _sl * SL_ELEMS; \
                size_t _ao = _sl * SL_ANE_X; \
                add3AndCopy512SliceQ6(_xp + HALF_ELEMS + _eo, _mp + HALF_ELEMS + _eo, _rp1 + _sl * SL_Q6_BYTES, _ax + _aho1 + _ao, _xst, (int)SL_CH); \
            }); \
            shmRelease(shm, _sq1); \
            if (g_prof) pf_cpu += (now_us() - _tc2); \
        } else { \
            memcpy(shm->pf_send_buf, _mp, SHM_PF256_BYTES); \
            double _tr0 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr0 - _tc0); \
            uint64_t _sq0 = shmStartExchange256Buf(shm, seq, 0u); \
            shmWaitExchange256(shm, _sq0); \
            shmRelease(shm, _sq0); \
            double _tc1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
            memcpy(shm->pf_send_buf, _mp + HALF_ELEMS, SHM_PF256_BYTES); \
            uint64_t _sq1 = shmStartExchange256Buf(shm, seq, 1u); \
            const _Float16 *_rp0 = (const _Float16 *)shm->pf256_recv_buf; \
            dispatch_apply(4, par_q, ^(size_t _sl) { \
                size_t _eo = _sl * SL_ELEMS; \
                size_t _ao = _sl * SL_ANE_X; \
                add3AndCopy512Slice(_xp + _eo, _mp + _eo, _rp0 + _eo, _ax + _ao, _xst, (int)SL_CH); \
            }); \
            double _tr1 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_cpu += (_tr1 - _tc1); \
            shmWaitExchange256(shm, _sq1); \
            double _tc2 = g_prof ? now_us() : 0.0; \
            if (g_prof) pf_rdma_wait += (_tc2 - _tr1); \
            const _Float16 *_rp1 = (const _Float16 *)shm->pf256_recv_buf2; \
            size_t _aho1 = HALF_CH * (size_t)_xst; \
            dispatch_apply(4, par_q, ^(size_t _sl) { \
                size_t _eo = _sl * SL_ELEMS; \
                size_t _ao = _sl * SL_ANE_X; \
                add3AndCopy512Slice(_xp + HALF_ELEMS + _eo, _mp + HALF_ELEMS + _eo, _rp1 + _eo, _ax + _aho1 + _ao, _xst, (int)SL_CH); \
            }); \
            shmRelease(shm, _sq1); \
            if (g_prof) pf_cpu += (now_us() - _tc2); \
        } \
    } while (0)

    #define EOCT512(li, pp) do { \
        oct_seq[(pp)] = aneEnqueuePrepacked(R->ane_bind64_8[(pp)][(li)], (li)); \
        if (R->pf_gpu_ch[(li)] > 0) { \
            cb_f[(pp)] = [q commandBufferWithUnretainedReferences]; \
            id<MTLComputeCommandEncoder> _ef = [cb_f[(pp)] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
            encodeGpuFFNSlicePF64(_ef, P512, &R->L[(li)], R->pf_gpu_ch[(li)], B->x512[(pp)], B->f512[(pp)]); \
            [_ef endEncoding]; [cb_f[(pp)] commit]; \
        } \
    } while (0)

    #define COCT512(prev_li, pp, next_li) do { \
        aneWaitSeq(oct_seq[(pp)], &pf_ane_busy, &pf_ane_wait); \
        if (cb_f[(pp)]) { \
            [cb_f[(pp)] waitUntilCompleted]; \
            if (g_prof) pf_gffn += cbGpuUs(cb_f[(pp)]); \
            cb_f[(pp)] = nil; \
        } \
        const _Float16 *_fg = (R->pf_gpu_ch[(prev_li)] > 0) ? (const _Float16 *)B->f512[(pp)].contents : NULL; \
        _Float16 *_xp = (_Float16 *)B->x512[(pp)].contents; \
        const _Float16 *_ay = yp_ane[(pp)]; \
        int64_t _yst = R->ane_yst64_8; \
        _Float16 *_sb = (_Float16 *)shm->pf_send_buf; \
        if (!_fg && _yst == 512) { \
            double _tc0 = g_prof ? now_us() : 0.0; \
            if (use_pf_q6) { \
                uint8_t *_qsb = shm->pf_send_buf; \
                dispatch_apply(4, par_q, ^(size_t _sl) { \
                    quantQ6_512Slice(_ay + _sl * SL_ELEMS, _qsb + _sl * SL_Q6_BYTES, SL_Q6_BLKS); \
                }); \
                double _tr0 = g_prof ? now_us() : 0.0; \
                if (g_prof) pf_cpu += (_tr0 - _tc0); \
                uint64_t _sq0 = shmStartExchange256BufBytes(shm, seq, 0u, PF_Q6_HALF_RDMA); \
                shmWaitExchange256(shm, _sq0); \
                shmRelease(shm, _sq0); \
                double _tc1 = g_prof ? now_us() : 0.0; \
                if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
                dispatch_apply(4, par_q, ^(size_t _sl) { \
                    quantQ6_512Slice(_ay + HALF_ELEMS + _sl * SL_ELEMS, _qsb + _sl * SL_Q6_BYTES, SL_Q6_BLKS); \
                }); \
                uint64_t _sq1 = shmStartExchange256BufBytes(shm, seq, 1u, PF_Q6_HALF_RDMA); \
                const uint8_t *_rp0 = shm->pf256_recv_buf; \
                dispatch_apply(4, par_q, ^(size_t _sl) { \
                    size_t _eo = _sl * SL_ELEMS; \
                    add3InPlace512SliceQ6(_xp + _eo, _ay + _eo, _rp0 + _sl * SL_Q6_BYTES, SL_Q6_BLKS); \
                }); \
                double _tr1 = g_prof ? now_us() : 0.0; \
                if (g_prof) pf_cpu += (_tr1 - _tc1); \
                shmWaitExchange256(shm, _sq1); \
                double _tc2 = g_prof ? now_us() : 0.0; \
                if (g_prof) pf_rdma_wait += (_tc2 - _tr1); \
                const uint8_t *_rp1 = shm->pf256_recv_buf2; \
                dispatch_apply(4, par_q, ^(size_t _sl) { \
                    size_t _eo = _sl * SL_ELEMS; \
                    add3InPlace512SliceQ6(_xp + HALF_ELEMS + _eo, _ay + HALF_ELEMS + _eo, _rp1 + _sl * SL_Q6_BYTES, SL_Q6_BLKS); \
                }); \
                shmRelease(shm, _sq1); \
                if (g_prof) pf_cpu += (now_us() - _tc2); \
            } else { \
                memcpy(_sb, _ay, SHM_PF256_BYTES); \
                double _tr0 = g_prof ? now_us() : 0.0; \
                if (g_prof) pf_cpu += (_tr0 - _tc0); \
                uint64_t _sq0 = shmStartExchange256Buf(shm, seq, 0u); \
                shmWaitExchange256(shm, _sq0); \
                shmRelease(shm, _sq0); \
                double _tc1 = g_prof ? now_us() : 0.0; \
                if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
                memcpy(_sb, _ay + HALF_ELEMS, SHM_PF256_BYTES); \
                uint64_t _sq1 = shmStartExchange256Buf(shm, seq, 1u); \
                const _Float16 *_rp0 = (const _Float16 *)shm->pf256_recv_buf; \
                dispatch_apply(4, par_q, ^(size_t _sl) { \
                    size_t _eo = _sl * SL_ELEMS; \
                    add3InPlace(_xp + _eo, _ay + _eo, _rp0 + _eo, TP2_PF_T); \
                }); \
                double _tr1 = g_prof ? now_us() : 0.0; \
                if (g_prof) pf_cpu += (_tr1 - _tc1); \
                shmWaitExchange256(shm, _sq1); \
                double _tc2 = g_prof ? now_us() : 0.0; \
                if (g_prof) pf_rdma_wait += (_tc2 - _tr1); \
                const _Float16 *_rp1 = (const _Float16 *)shm->pf256_recv_buf2; \
                dispatch_apply(4, par_q, ^(size_t _sl) { \
                    size_t _eo = _sl * SL_ELEMS; \
                    add3InPlace(_xp + HALF_ELEMS + _eo, _ay + HALF_ELEMS + _eo, _rp1 + _eo, TP2_PF_T); \
                }); \
                shmRelease(shm, _sq1); \
                if (g_prof) pf_cpu += (now_us() - _tc2); \
            } \
        } else { \
            for (int _hf = 0; _hf < 2; _hf++) { \
                size_t _ho = (size_t)_hf * HALF_ELEMS; \
                size_t _aho = (size_t)_hf * HALF_CH * (size_t)_yst; \
                double _tc0 = g_prof ? now_us() : 0.0; \
                dispatch_apply(4, par_q, ^(size_t _sl) { \
                    size_t _eo = _sl * SL_ELEMS; \
                    size_t _ao = _sl * SL_ANE_Y; \
                    packAne512Slice(_ay + _aho + _ao, _yst, _fg ? (_fg + _ho + _eo) : NULL, _sb + _eo, (int)SL_CH); \
                }); \
                double _tr0 = g_prof ? now_us() : 0.0; \
                if (g_prof) pf_cpu += (_tr0 - _tc0); \
                uint64_t _sq = shmExchange256(shm, seq); \
                double _tc1 = g_prof ? now_us() : 0.0; \
                if (g_prof) pf_rdma_wait += (_tc1 - _tr0); \
                const _Float16 *_rp = (const _Float16 *)shm->pf256_recv_buf; \
                dispatch_apply(4, par_q, ^(size_t _sl) { \
                    size_t _eo = _sl * SL_ELEMS; \
                    add3InPlace(_xp + _ho + _eo, _sb + _eo, _rp + _eo, TP2_PF_T); \
                }); \
                shmRelease(shm, _sq); \
                if (g_prof) pf_cpu += (now_us() - _tc1); \
            } \
        } \
        if (want_taps && taps_base) { \
            int _ti = -1; \
            for (int _k = 0; _k < TP2_NTAPS; _k++) { \
                if ((prev_li) == TAP_LAYERS[_k]) { _ti = _k; break; } \
            } \
            if (_ti >= 0) { \
                captureTapNV((const uint16_t *)_xp, taps_base + (size_t)((pp) * 512u) * TP2_NTAPS * TP2_HID, \
                             _ti, (int)nvP[(pp)], 512); \
            } \
        } \
        if ((next_li) < R->n_layers) { QMIX512((next_li), (pp)); } \
    } while (0)

    for (int p = 0; p < NP8; p++) { QMIX512(layer_start, p); }
    for (int step = 0; step < total_steps; step++) {
        @autoreleasepool {
            int i = layer_start + step / NP8, pp = step % NP8;
            DMIX512(i, pp);
            EOCT512(i, pp);
            if (step >= D) {
                int ps = step - D;
                int pi = layer_start + ps / NP8, ppp = ps % NP8;
                int next_li = (pi + 1 < layer_end) ? (pi + 1) : R->n_layers;
                COCT512(pi, ppp, next_li);
            }
        }
    }
    for (int ps = total_steps - D; ps < total_steps; ps++) {
        @autoreleasepool {
            int pi = layer_start + ps / NP8, ppp = ps % NP8;
            COCT512(pi, ppp, R->n_layers);
        }
    }

    #undef QMIX512
    #undef DMIX512
    #undef EOCT512
    #undef COCT512

    if (want_taps && is_sliced && layer_end == R->n_layers && taps_base && ctrl) {
        memcpy(ctrl->xfer, taps_base, (size_t)nv_tot * TP2_NTAPS * TP2_HID * sizeof(uint16_t));
    }

    atomic_store_explicit(&g_gpu_busy, 0, memory_order_release);
    double t_lay = now_us();
    if (g_prof) {
        uint64_t cnt = ++g_prof_cnt;
        if (g_prof >= 2 || (cnt & 3u) == 1u) {
            double wl = (t_lay - t0) / 1e3;
            double scale64 = (double)TP2_NLAYERS / (double)R->n_layers;
            printf("PROF R%d PF%u_G512_F8(%dL,D=%d,%uK+%uK/%uK+%uK) p0=%u nv=%u | wall=%.1f ms (64L_eq=%.1f ms, %.0f tok/s) | gpu_mix=%.1f gpu_ffn=%.1f (gpu=%.0f%%) | ane_busy=%.1f ane_wait=%.1f | rdma_wait=%.1f | cpu=%.1f\n",
                   R->rank, nv_tot, R->n_layers, D, R->pf_ane_gdn / 1024u, R->pf_gpu_gdn / 1024u, R->pf_ane_attn / 1024u, R->pf_gpu_attn / 1024u, req->p0, nv_tot,
                   wl, wl * scale64, (double)nv_tot * 1e3 / fmax(wl * scale64, 0.001),
                   pf_gmix / 1e3, pf_gffn / 1e3, 100.0 * (pf_gmix + pf_gffn) / fmax(t_lay - t0, 1.0),
                   pf_ane_busy / 1e3, pf_ane_wait / 1e3, pf_rdma_wait / 1e3, pf_cpu / 1e3);
            fflush(stdout);
        }
    }

    BestTok best0 = {-1e30f, 0};
    if (want_logits) {
        best0 = runPrefillHead1(R, shm, seq, ctrl, (const _Float16 *)B->x512[NP8 - 1].contents, (int)(nvP[NP8 - 1] - 1), 512, "pf2048");
    }

    double t_end = now_us();
    if (resp) {
        resp->status = 0;
        resp->T = nv_tot;
        resp->Lmax = R->Lmax;
        resp->reserved = R->has_pf64 ? (TP2_CAP_PF64 | TP2_CAP_PF128 | TP2_CAP_PF256 | TP2_CAP_PF2048 | TP2_CAP_PF4096 | TP2_CAP_TOPK_RDMA) : TP2_CAP_TOPK_RDMA;
        resp->argmax[0] = best0.tok;
        resp->maxval[0] = best0.val;
        resp->ms_layers = (float)((t_lay - t0) / 1e3);
        resp->ms_head   = (float)((t_end - t_lay) / 1e3);
        resp->ms_total  = (float)((t_end - t0) / 1e3);
    }
}

// Standalone 2-Mac RDMA prefill go/no-go benchmark (--bench-pf 1792,8192,28416 --layers 8)
static void runBenchPF256(id<MTLCommandQueue> q, PipeT *P64, PipeT *P128, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                          Pf256Bufs *B, const char *p0_csv) {
    if (!R->has_pf64 || !P64 || !B) die("--bench-pf requires prefill T64 entries");
    g_prof = 2;
    int use384 = R->has_pf64_2 ? 1 : 0;
    int np = use384 ? g_pf_pairs : 2;
    int nstr = use384 ? 6 : 4;
    for (int s = 0; s < nstr; s++) {
        _Float16 *xp = (_Float16 *)B->x[s].contents;
        for (size_t k = 0; k < (size_t)TP2_HID * TP2_PF_T; k++) xp[k] = (_Float16)(((int)(k % 17) - 8) * 0.02f);
    }
    if (use384) {
        for (int p = 0; p < np; p++) {
            _Float16 *xp = (_Float16 *)B->x128[p].contents;
            for (size_t k = 0; k < (size_t)TP2_HID * 128u; k++) xp[k] = (_Float16)(((int)(k % 17) - 8) * 0.02f);
        }
    }
    for (int i = 0; i < R->n_layers; i++) {
        if (!R->L[i].is_attn) continue;
        memset(R->L[i].K8.contents, 1, R->L[i].K8.length);
        memset(R->L[i].V8.contents, 1, R->L[i].V8.length);
        memset(R->L[i].Vf.contents, 0x38, R->L[i].Vf.length);
        _Float16 *ks = (_Float16 *)R->L[i].KS.contents, *vs = (_Float16 *)R->L[i].VS.contents;
        for (size_t k = 0; k < (size_t)2 * R->Lmax; k++) { ks[k] = (_Float16)0.01f; vs[k] = (_Float16)0.01f; }
    }
    Tp2Req req; memset(&req, 0, sizeof req);
    req.op = use384 ? TP2_OP_PREFILL384 : TP2_OP_PREFILL256;
    req.count = use384 ? (uint32_t)(np * 128) : 256u;
    req.flags = use384 ? 4u : 0u;
    req.p0 = 0;
    int saved_prof = g_prof; g_prof = 0;
    if (use384) runPrefill384(q, P64, P128, R, shm, seq, B, NULL, &req, NULL);
    else        runPrefill256(q, P64, R, shm, seq, B, NULL, &req, NULL);
    g_prof = saved_prof;

    char buf[256]; strlcpy(buf, p0_csv, sizeof buf);
    char *save = NULL;
    for (char *tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        uint32_t p0 = (uint32_t)strtoul(tok, NULL, 10);
        if (p0 + req.count > R->Lmax) die("--bench-pf p0=%u + %u > Lmax=%u", p0, req.count, R->Lmax);
        req.p0 = p0;
        for (int rep = 0; rep < 3; rep++) {
            if (use384) {
                for (int p = 0; p < np; p++) {
                    _Float16 *xp = (_Float16 *)B->x128[p].contents;
                    for (size_t k = 0; k < (size_t)TP2_HID * 128u; k++) xp[k] = (_Float16)(((int)((k + rep) % 17) - 8) * 0.02f);
                }
            } else {
                for (int s = 0; s < nstr; s++) {
                    _Float16 *xp = (_Float16 *)B->x[s].contents;
                    for (size_t k = 0; k < (size_t)TP2_HID * TP2_PF_T; k++) xp[k] = (_Float16)(((int)((k + rep) % 17) - 8) * 0.02f);
                }
            }
            if (use384) runPrefill384(q, P64, P128, R, shm, seq, B, NULL, &req, NULL);
            else        runPrefill256(q, P64, R, shm, seq, B, NULL, &req, NULL);
        }
    }
}

// ---- Localhost Unix Socket Exact I/O -------------------------------------------------------------------------------
static int sock_recv_exact(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf; size_t got = 0;
    while (got < n) {
        ssize_t k = recv(fd, p + got, n - got, 0);
        if (k < 0 && errno == EINTR) { if (g_sig_stop) return -1; continue; }
        if (k <= 0) return -1;
        got += (size_t)k;
    }
    return 0;
}
static int sock_send_exact(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf; size_t sent = 0;
    while (sent < n) {
        ssize_t k = send(fd, p + sent, n - sent, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return -1;
        sent += (size_t)k;
    }
    return 0;
}

// ---- Rank 1 Daemon Loop --------------------------------------------------------------------------------------------
static void runRank1Loop(id<MTLDevice> dev, id<MTLCommandQueue> q, PipeT *P, PipeT *P8, PipeT *P64, PipeT *P128, PipeT *P256, PipeT *P512, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                         id<MTLBuffer> xbuf, id<MTLBuffer> mix_send, id<MTLBuffer> xbuf64, id<MTLBuffer> mix_send64,
                         Pf128Bufs *pf128, Pf256Bufs *pf256) {
    printf("WORKER R1: ready (T=%d slots=%d dyn_t8=%d emb_ids=%d pf64=%d pf128=%d pf256=%d pf384=%d pf768=%d pf1024=%d pf2048=%d pf4096=%d tgpu=%d topk_rdma=1 prof=%d), waiting for commands from R0 via helper...\n",
           R->T, g_num_slots, R->has_dyn_t8, R->emb_fp16 != NULL, R->has_pf64, R->has_pf64, R->has_pf64, R->has_pf64_2, R->has_pf64_2, R->has_pf64_4, R->has_pf64_8, R->has_pf64_8,
           P512 ? 512 : (P256 ? 256 : ((P128 && g_pf_tgpu == 128) ? 128 : 64)), g_prof); fflush(stdout);
    uint32_t ack = 0xA5A50001u;
    while (!g_sig_stop) {
        Tp2Req req;
        memset(&req, 0, sizeof req);
        shmRecvBulk(shm, seq, &req, sizeof req, 1);
        if (g_sig_stop) break;

        if (req.op == TP2_OP_QUIT) {
            shmSendBulk(shm, seq, &ack, sizeof ack);
            break;
        } else if (req.op == TP2_OP_PING) {
            int has_dh = (R->has_dyn_t8 && R->head_bind8 != NULL) || (R->T == 8 && R->head_bind != NULL);
            int has_gd = 0;
            int has_b2 = 0;
            if (@available(macOS 26.0, *)) {
                has_gd = (g_gd.ready && g_m4.ready && (P8 != NULL || P->T == 8) && has_dh);
                has_b2 = (g_num_slots > 1 && R->T == 16 && P8 != NULL && g_m4.ready && R->head_bind != NULL);
            }
            uint32_t pack = ack | (R->has_pf64 ? 0x100u : 0u) | 0x200u | 0x400u | 0x800u
                          | (R->has_pf64_2 ? 0x3000u : 0u) | (R->has_pf64_4 ? 0x4000u : 0u)
                          | (R->has_pf64_8 ? 0x8000u : 0u)
                          | (R->has_dyn_t8 ? 0x02u : 0u)
                          | (R->emb_fp16 ? 0x04u : 0u)
                          | (R->has_pf64_8 ? 0x08u : 0u)
                          | (has_dh ? 0x10u : 0u)
                          | (has_gd ? 0x20u : 0u)
                          | (g_num_slots > 1 ? 0x40u : 0u)
                          | (has_b2 ? 0x80u : 0u);
            shmSendBulk(shm, seq, &pack, sizeof pack);
        } else if (req.op == TP2_OP_RESET) {
            // Flush any deferred multi-slot commits (g_pend_cm4) for OTHER active slots before resetting g_active_slot!
            flushPendingCommit(q, P, P8, R);
            resetState64(R, (int)(req.flags & 1u));
            resetGpuDrafter(&g_gd);
            shmSendBulk(shm, seq, &ack, sizeof ack);
        } else if (req.op == TP2_OP_PUSH_GDN) {
            flushPendingCommit(q, P, P8, R);
            shmRecvBulk(shm, seq, shm->bulk_buf, TP2_GDN_RANK_BYTES, 0);
            if (req.layer < (uint32_t)R->n_layers && !R->L[req.layer].is_attn) {
                applyGdnRank(&R->L[req.layer], shm->bulk_buf);
            }
            shmSendBulk(shm, seq, &ack, sizeof ack);
        } else if (req.op == TP2_OP_PULL_GDN) {
            flushPendingCommit(q, P, P8, R);
            if (req.layer < (uint32_t)R->n_layers && !R->L[req.layer].is_attn) {
                extractGdnRank(&R->L[req.layer], shm->bulk_buf);
            }
            shmSendBulk(shm, seq, shm->bulk_buf, TP2_GDN_RANK_BYTES);
        } else if (req.op == TP2_OP_PUSH_KV) {
            flushPendingCommit(q, P, P8, R);
            uint32_t nb = (uint32_t)kvChunkBytes(req.count);
            shmRecvBulk(shm, seq, shm->bulk_buf, nb, 0);
            if (req.layer < (uint32_t)R->n_layers && R->L[req.layer].is_attn && req.p0 + req.count <= R->Lmax) {
                applyKvRank(&R->L[req.layer], R->Lmax, req.p0, req.count, shm->bulk_buf);
            }
            shmSendBulk(shm, seq, &ack, sizeof ack);
        } else if (req.op == TP2_OP_PULL_KV) {
            flushPendingCommit(q, P, P8, R);
            uint32_t nb = (uint32_t)kvChunkBytes(req.count);
            if (req.layer < (uint32_t)R->n_layers && R->L[req.layer].is_attn && req.p0 + req.count <= R->Lmax) {
                extractKvRank(&R->L[req.layer], R->Lmax, req.p0, req.count, shm->bulk_buf);
            }
            shmSendBulk(shm, seq, shm->bulk_buf, nb);
        } else if (req.op == TP2_OP_VERIFY) {
            int T_run = (int)req.count;
            PipeT *P_use = (T_run == 8 && P8) ? P8 : P;
            if ((req.flags & TP2_VFLAG_EMB_IDS) && R->emb_fp16) {
                gatherEmbIdsToXDec(R->emb_fp16, req.commit_path, T_run, (uint16_t *)xbuf.contents);
            } else if (T_run == 16 && R->has_dyn_t8) {
                uint32_t sp = shmExchange16(shm, seq, (uint32_t)(TP2_HID * 16 * 2));
                memcpy(xbuf.contents, shm->recv_buf[sp & 0xffu], 81920u);
                memcpy((uint8_t *)xbuf.contents + 81920u, shm->recv_buf[(sp >> 8) & 0xffu], 81920u);
                shmRelease(shm, *seq);
            } else {
                uint32_t sl = shmExchange(shm, seq, (uint32_t)(TP2_HID * T_run * 2));
                memcpy(xbuf.contents, shm->recv_buf[sl], (size_t)TP2_HID * (size_t)T_run * 2u);
                shmRelease(shm, *seq);
            }
            runVerify64(q, P_use, P, P8, R, shm, seq, xbuf, mix_send, NULL, &req, NULL, T_run);
        } else if (req.op == TP2_OP_COMMIT) {
            kaTouch();
            flushPendingCommit(q, P, P8, R);
            int T_cm = (R->last_T > 0) ? R->last_T : R->T;
            PipeT *P_cm = (T_cm == 8 && P8) ? P8 : P;
            TreeGDNPrm tp; AttnPrm ap;
            int32_t dummy_p[16] = {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
            buildTreePrm(&tp, &ap, dummy_p, req.commit_path, (int)req.count, T_cm);
            @autoreleasepool { commitRank64(q, P_cm, R, req.p0, &tp); }
            shmSendBulk(shm, seq, &ack, sizeof ack);
        } else if (req.op == TP2_OP_PREFILL64) {
            flushPendingCommit(q, P, P8, R);
            shmRecvBulk(shm, seq, xbuf64.contents, (uint32_t)SHM_PF_BYTES, 0);
            runPrefill64(q, P64, R, shm, seq, xbuf64, mix_send64, NULL, &req, NULL);
        } else if (req.op == TP2_OP_PREFILL128) {
            flushPendingCommit(q, P, P8, R);
            shmRecvBulk(shm, seq, shm->bulk_buf, (uint32_t)(2 * SHM_PF_BYTES), 0);
            memcpy(pf128->xA.contents, shm->bulk_buf, SHM_PF_BYTES);
            memcpy(pf128->xB.contents, shm->bulk_buf + SHM_PF_BYTES, SHM_PF_BYTES);
            runPrefill128(q, P64, R, shm, seq, pf128, NULL, &req, NULL);
        } else if (req.op == TP2_OP_PREFILL256) {
            flushPendingCommit(q, P, P8, R);
            shmRecvBulk(shm, seq, shm->bulk_buf, (uint32_t)(4 * SHM_PF_BYTES), 0);
            for (int s = 0; s < 4; s++) memcpy(pf256->x[s].contents, shm->bulk_buf + (size_t)s * SHM_PF_BYTES, SHM_PF_BYTES);
            runPrefill256(q, P64, R, shm, seq, pf256, NULL, &req, NULL);
        } else if (req.op == TP2_OP_PREFILL384) {
            flushPendingCommit(q, P, P8, R);
            shmRecvBulk(shm, seq, shm->bulk_buf, (uint32_t)(6 * SHM_PF_BYTES), 0);
            for (int s = 0; s < 6; s++) memcpy(pf256->x[s].contents, shm->bulk_buf + (size_t)s * SHM_PF_BYTES, SHM_PF_BYTES);
            runPrefill384(q, P64, P128, R, shm, seq, pf256, NULL, &req, NULL);
        } else if (req.op == TP2_OP_PREFILL768) {
            flushPendingCommit(q, P, P8, R);
            int np = (int)((req.count + 127u) / 128u);
            if (np < 2) np = 2;
            if (np > 6) np = 6;
            int np_a = (np > 3) ? 3 : np;
            shmRecvBulk(shm, seq, shm->bulk_buf, (uint32_t)(np_a * 2 * SHM_PF_BYTES), 0);
            for (int p = 0; p < np_a; p++) memcpy(pf256->x128[p].contents, shm->bulk_buf + (size_t)p * 2 * SHM_PF_BYTES, 2 * SHM_PF_BYTES);
            if (np > 3) {
                int np_b = np - 3;
                shmRecvBulk(shm, seq, shm->bulk_buf, (uint32_t)(np_b * 2 * SHM_PF_BYTES), 0);
                for (int p = 0; p < np_b; p++) memcpy(pf256->x128[3 + p].contents, shm->bulk_buf + (size_t)p * 2 * SHM_PF_BYTES, 2 * SHM_PF_BYTES);
            }
            req.flags |= 4u;
            runPrefill384(q, P64, P128, R, shm, seq, pf256, NULL, &req, NULL);
        } else if (req.op == TP2_OP_PREFILL1024) {
            flushPendingCommit(q, P, P8, R);
            int np4 = (int)((req.count + 255u) / 256u);
            if (np4 < 2) np4 = 2;
            if (np4 > 4) np4 = 4;
            uint32_t quad_b = (uint32_t)(4 * SHM_PF_BYTES);
            for (int p = 0; p < np4; p++) {
                shmRecvBulk(shm, seq, shm->bulk_buf, quad_b, 0);
                memcpy(pf256->x256[p].contents, shm->bulk_buf, quad_b);
            }
            runPrefill1024(q, P256, R, shm, seq, pf256, NULL, &req, NULL);
        } else if (req.op == TP2_OP_PREFILL2048) {
            flushPendingCommit(q, P, P8, R);
            int np8 = (int)((req.count + 511u) / 512u);
            if (np8 < 2) np8 = 2;
            if (np8 > 8) np8 = 8;
            int layer_start = (int)(req.layer & 0xFFu);
            if (layer_start == 0) {
                if (req.flags & TP2_PFLAG_IDS) {
                    shmRecvBulk(shm, seq, shm->bulk_buf, req.count * 4u, 0);
                    gatherEmbIdsToX512(R->emb_fp16, (const int32_t *)shm->bulk_buf, req.count, pf256->x512, np8);
                } else {
                    uint32_t half_b = (uint32_t)SHM_PF256_BYTES;
                    for (int p = 0; p < np8; p++) {
                        shmRecvBulk(shm, seq, shm->bulk_buf, half_b, 0);
                        memcpy(pf256->x512[p].contents, shm->bulk_buf, half_b);
                        shmRecvBulk(shm, seq, shm->bulk_buf, half_b, 0);
                        memcpy((uint8_t *)pf256->x512[p].contents + half_b, shm->bulk_buf, half_b);
                    }
                }
            }
            runPrefill2048(q, P512, R, shm, seq, pf256, NULL, &req, NULL);
        } else if (req.op == TP2_OP_DRAFT_HEAD) {
            runDraftHead8(R, shm, seq, NULL, &req, NULL);
        } else if (req.op == TP2_OP_DRAFT_SYNC) {
            runDraftSync(R, shm, seq, NULL, &req, NULL);
        } else if (req.op == TP2_OP_DRAFT_STEP) {
            runDraftStep(q, P, P8, R, shm, seq, mix_send, NULL, &req, NULL);
        } else if (req.op == TP2_OP_SET_SLOT) {
            int allow_shrink = (req.flags & TP2_SLOT_ALLOW_SHRINK) ? 1 : 0;
            int rc = selectSlot(dev, q, P, P8, R, (int)req.layer, req.count, req.p0, allow_shrink);
            uint32_t out_ack = (rc == 0) ? ack : (uint32_t)rc;
            shmSendBulk(shm, seq, &out_ack, sizeof out_ack);
        } else if (req.op == TP2_OP_CLONE_SLOT) {
            int src = (int)req.layer;
            int dst = (int)(req.flags & 0xFFu);
            int use_sys = (req.flags & TP2_CLONE_USE_SYS) ? 1 : 0;
            int rc = cloneSlot(dev, q, P, P8, R, src, dst, req.count, req.p0, use_sys);
            uint32_t out_ack = (rc == 0) ? ack : (uint32_t)rc;
            shmSendBulk(shm, seq, &out_ack, sizeof out_ack);
        } else if (req.op == TP2_OP_FREE_SLOT) {
            int rc = freeSlotKv(q, P, P8, R, (int)req.layer);
            uint32_t out_ack = (rc == 0) ? ack : (uint32_t)rc;
            shmSendBulk(shm, seq, &out_ack, sizeof out_ack);
        } else if (req.op == TP2_OP_SAVE_SYS) {
            int rc = saveSysSnap(q, P, P8, R, (int)req.layer, req.count);
            uint32_t out_ack = (rc == 0) ? ack : (uint32_t)rc;
            shmSendBulk(shm, seq, &out_ack, sizeof out_ack);
        } else if (req.op == TP2_OP_VERIFY_BATCH2) {
            if ((req.flags & TP2_VFLAG_EMB_IDS) && R->emb_fp16) {
                gatherEmbIdsToXDec(R->emb_fp16, req.commit_path, 16, (uint16_t *)xbuf.contents);
            } else if (R->has_dyn_t8) {
                uint32_t sp = shmExchange16(shm, seq, (uint32_t)(TP2_HID * 16 * 2));
                memcpy(xbuf.contents, shm->recv_buf[sp & 0xffu], 81920u);
                memcpy((uint8_t *)xbuf.contents + 81920u, shm->recv_buf[(sp >> 8) & 0xffu], 81920u);
                shmRelease(shm, *seq);
            } else {
                uint32_t sl = shmExchange(shm, seq, (uint32_t)(TP2_HID * 16 * 2));
                memcpy(xbuf.contents, shm->recv_buf[sl], (size_t)TP2_HID * 16u * 2u);
                shmRelease(shm, *seq);
            }
            runVerifyBatch2(q, P, P8, R, shm, seq, xbuf, mix_send, NULL, &req, NULL);
        } else if (req.op == TP2_OP_COMMIT_BATCH2) {
            kaTouch();
            flushPendingCommit(q, P, P8, R);
            int sa = (int)(req.layer & 0xFFu), sb = (int)((req.layer >> 8) & 0xFFu);
            int lenA = (int)(req.flags & 0xFFu), lenB = (int)((req.flags >> 8) & 0xFFu);
            TreeGDNPrm tpA, tpB; AttnPrm apA, apB;
            int32_t dummy_p[16] = {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
            if (lenA > 0) buildTreePrm(&tpA, &apA, dummy_p, req.commit_path,     lenA, 8);
            if (lenB > 0) buildTreePrm(&tpB, &apB, dummy_p, req.commit_path + 8, lenB, 8);
            @autoreleasepool { commitSlotPairM4(q, P8, R, sa, req.p0, &tpA, lenA > 0, sb, req.count, &tpB, lenB > 0); }
            shmSendBulk(shm, seq, &ack, sizeof ack);
        } else if (req.op == TP2_OP_VERIFY_BATCH4) {
            Tp2Batch4VerifyHdr hdr;
            shmRecvBulk(shm, seq, &hdr, sizeof hdr, 0);
            gatherEmbIdsToXDec(R->emb_fp16, hdr.token_ids, 32, (uint16_t *)xbuf64.contents);
            runVerifyBatch4(q, g_P32, P, P8, R, shm, seq, xbuf64, mix_send64, mix_send, NULL, &req, &hdr, NULL);
        } else if (req.op == TP2_OP_DRAFT_BATCH) {
            Tp2BatchDraftHdr hdr;
            shmRecvBulk(shm, seq, &hdr, sizeof hdr, 0);
            runDraftBatch(q, P, P8, g_P32, R, shm, seq, mix_send, mix_send64, NULL, &req, &hdr, NULL);
        } else {
            fprintf(stderr, "WORKER R1: unknown op %u\n", req.op);
            break;
        }
    }
    printf("WORKER R1: exiting cleanly.\n"); fflush(stdout);
}

// ---- Rank 0 Daemon Loop (Unix Socket + Control SHM) ----------------------------------------------------------------
static void runRank0Loop(id<MTLDevice> dev, id<MTLCommandQueue> q, PipeT *P, PipeT *P8, PipeT *P64, PipeT *P128, PipeT *P256, PipeT *P512, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                         id<MTLBuffer> xbuf, id<MTLBuffer> mix_send, id<MTLBuffer> xbuf64, id<MTLBuffer> mix_send64,
                         Pf128Bufs *pf128, Pf256Bufs *pf256, const char *sockPath, const char *ctrlShmName) {
    shm_unlink(ctrlShmName);
    int cfd = shm_open(ctrlShmName, O_CREAT | O_RDWR, 0600);
    if (cfd < 0) die("shm_open ctrl %s: %s", ctrlShmName, strerror(errno));
    if (ftruncate(cfd, sizeof(Tp2CtrlShm)) != 0) die("ftruncate ctrl: %s", strerror(errno));
    Tp2CtrlShm *ctrl = (Tp2CtrlShm *)mmap(NULL, sizeof(Tp2CtrlShm), PROT_READ | PROT_WRITE, MAP_SHARED, cfd, 0);
    close(cfd);
    if (ctrl == MAP_FAILED) die("mmap ctrl failed");
    memset(ctrl, 0, sizeof(Tp2CtrlShm));

    unlink(sockPath);
    int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (lfd < 0) die("unix socket: %s", strerror(errno));
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    addr.sun_family = AF_UNIX;
    strlcpy(addr.sun_path, sockPath, sizeof addr.sun_path);
    if (bind(lfd, (struct sockaddr *)&addr, sizeof addr) != 0) die("bind %s: %s", sockPath, strerror(errno));
    if (listen(lfd, 4) != 0) die("listen %s: %s", sockPath, strerror(errno));

    printf("WORKER R0: READY sock=%s ctrl_shm=%s (T=%d dyn_t8=%d emb_ids=%d pf64=%d pf4096=%d topk_rdma=1 prof=%d Lmax=%u)\n",
           sockPath, ctrlShmName, R->T, R->has_dyn_t8, R->emb_fp16 != NULL, R->has_pf64, R->has_pf64_8, g_prof, R->Lmax);
    fflush(stdout);

    int quit_all = 0;
    while (!g_sig_stop && !quit_all) {
        int cli = accept(lfd, NULL, NULL);
        if (cli < 0) {
            if (errno == EINTR) continue;
            die("accept: %s", strerror(errno));
        }
        printf("WORKER R0: client connected\n"); fflush(stdout);
        while (!g_sig_stop && !quit_all) {
            Tp2Req req;
            if (sock_recv_exact(cli, &req, sizeof req) != 0) break;
            Tp2Resp resp;
            memset(&resp, 0, sizeof resp);
            resp.T = (uint32_t)R->T;
            resp.Lmax = R->Lmax;
            resp.reserved = R->has_pf64 ? (TP2_CAP_PF64 | TP2_CAP_PF128 | TP2_CAP_PF256 | TP2_CAP_TOPK_RDMA) : TP2_CAP_TOPK_RDMA;
            uint32_t ack = 0;

            if (req.op == TP2_OP_PING) {
                shmSendBulk(shm, seq, &req, sizeof req);
                shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                int r1_pf64 = (ack & 0x100u) != 0;
                int r1_pf128 = (ack & 0x200u) != 0;
                int r1_topk = (ack & 0x400u) != 0;
                int r1_pf256 = (ack & 0x800u) != 0;
                int r1_pf384 = (ack & 0x1000u) != 0;
                int r1_pf768 = (ack & 0x2000u) != 0;
                int r1_pf1024 = (ack & 0x4000u) != 0;
                int r1_pf2048 = (ack & 0x8000u) != 0;
                int r1_dyn_t8 = (ack & 0x02u) != 0;
                int r1_emb_ids = (ack & 0x04u) != 0;
                int r1_pf4096 = (ack & 0x08u) != 0;
                int r1_draft_head = (ack & 0x10u) != 0;
                int r1_gpu_draft = (ack & 0x20u) != 0;
                int r1_multi_slot = (ack & 0x40u) != 0;
                int r1_batch2 = (ack & 0x80u) != 0;
                int r0_draft_head = (R->has_dyn_t8 && R->head_bind8 != NULL) || (R->T == 8 && R->head_bind != NULL);
                int r0_gpu_draft = 0;
                int r0_batch2 = 0;
                if (@available(macOS 26.0, *)) {
                    r0_gpu_draft = (g_gd.ready && g_m4.ready && (P8 != NULL || P->T == 8) && r0_draft_head);
                    r0_batch2 = (g_num_slots > 1 && R->T == 16 && P8 != NULL && g_m4.ready && R->head_bind != NULL);
                }
                resp.status = ((ack & 0xFFFF0001u) == 0xA5A50001u) ? 0 : -1;
                resp.Lmax = g_max_slot_lmax;
                uint32_t caps = 0;
                if (R->has_pf64 && r1_pf64) caps |= TP2_CAP_PF64;
                if (R->has_pf64 && r1_pf64 && r1_pf128) caps |= TP2_CAP_PF128;
                if (R->has_pf64 && r1_pf64 && r1_pf256) caps |= TP2_CAP_PF256;
                if (R->has_pf64_2 && r1_pf384) caps |= TP2_CAP_PF384;
                if (R->has_pf64_2 && r1_pf768) caps |= TP2_CAP_PF768;
                if (R->has_pf64_4 && r1_pf1024) caps |= TP2_CAP_PF1024;
                if (R->has_pf64_8 && r1_pf2048) caps |= TP2_CAP_PF2048;
                if (R->has_pf64_8 && r1_pf4096) caps |= TP2_CAP_PF4096;
                if (R->has_dyn_t8 && r1_dyn_t8) caps |= TP2_CAP_DYN_T8;
                if (R->emb_fp16 && r1_emb_ids) caps |= TP2_CAP_EMB_IDS;
                if (r0_draft_head && r1_draft_head) caps |= TP2_CAP_DRAFT_HEAD;
                if (r0_gpu_draft && r1_gpu_draft) caps |= TP2_CAP_GPU_DRAFT;
                if (g_num_slots > 1 && r1_multi_slot) caps |= TP2_CAP_MULTI_SLOT;
                if (r0_batch2 && r1_batch2) caps |= TP2_CAP_BATCH2;
                if (r0_batch2 && r1_batch2 && R->pure_gpu_ffn && g_P32 != NULL && mix_send64 != nil && xbuf64 != nil && R->emb_fp16 && r1_emb_ids && r1_pf64) {
                    caps |= TP2_CAP_BATCH4;
                }
                if (r0_gpu_draft && r1_gpu_draft && r0_batch2 && r1_batch2 && g_P32 != NULL && g_gd.b_ready && R->emb_fp16 && r1_emb_ids && r1_pf64) {
                    caps |= TP2_CAP_DRAFT_BATCH;
                }
                if (r1_topk) caps |= TP2_CAP_TOPK_RDMA;
                resp.reserved = caps;
            } else if (req.op == TP2_OP_RESET) {
                // Flush any deferred multi-slot commits (g_pend_cm4) for OTHER active slots before resetting g_active_slot!
                shmSendBulk(shm, seq, &req, sizeof req);
                flushPendingCommit(q, P, P8, R);
                resetState64(R, (int)(req.flags & 1u));
                resetGpuDrafter(&g_gd);
                shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                resp.status = 0;
            } else if (req.op == TP2_OP_PUSH_GDN) {
                if (req.layer >= (uint32_t)R->n_layers || R->L[req.layer].is_attn) {
                    resp.status = -2;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    shmSendBulk(shm, seq, ctrl->xfer + TP2_GDN_RANK_BYTES, TP2_GDN_RANK_BYTES);
                    applyGdnRank(&R->L[req.layer], ctrl->xfer);
                    shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                    resp.status = 0;
                }
            } else if (req.op == TP2_OP_PULL_GDN) {
                if (req.layer >= (uint32_t)R->n_layers || R->L[req.layer].is_attn) {
                    resp.status = -2;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    extractGdnRank(&R->L[req.layer], ctrl->xfer);
                    shmRecvBulk(shm, seq, ctrl->xfer + TP2_GDN_RANK_BYTES, TP2_GDN_RANK_BYTES, 0);
                    resp.status = 0;
                }
            } else if (req.op == TP2_OP_PUSH_KV) {
                if (req.layer >= (uint32_t)R->n_layers || !R->L[req.layer].is_attn || req.count == 0 ||
                    req.count > TP2_KV_MAX_CHUNK || req.p0 + req.count > R->Lmax) {
                    resp.status = -3;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    uint32_t nb = (uint32_t)kvChunkBytes(req.count);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    shmSendBulk(shm, seq, ctrl->xfer + nb, nb);
                    applyKvRank(&R->L[req.layer], R->Lmax, req.p0, req.count, ctrl->xfer);
                    shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                    resp.status = 0;
                }
            } else if (req.op == TP2_OP_PULL_KV) {
                if (req.layer >= (uint32_t)R->n_layers || !R->L[req.layer].is_attn || req.count == 0 ||
                    req.count > TP2_KV_MAX_CHUNK || req.p0 + req.count > R->Lmax) {
                    resp.status = -3;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    uint32_t nb = (uint32_t)kvChunkBytes(req.count);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    extractKvRank(&R->L[req.layer], R->Lmax, req.p0, req.count, ctrl->xfer);
                    shmRecvBulk(shm, seq, ctrl->xfer + nb, nb, 0);
                    resp.status = 0;
                }
            } else if (req.op == TP2_OP_VERIFY) {
                int T_run = (int)req.count;
                int ok_T = (T_run == R->T) || (R->has_dyn_t8 && T_run == 8);
                if (!ok_T || req.p0 + (uint32_t)T_run > R->Lmax) {
                    resp.status = -4;
                } else {
                    PipeT *P_use = (T_run == 8 && P8) ? P8 : P;
                    int by_ids = ((req.flags & TP2_VFLAG_EMB_IDS) != 0) && (R->emb_fp16 != NULL);
                    if (!by_ids) req.flags &= ~TP2_VFLAG_EMB_IDS;
                    shmSendBulk(shm, seq, &req, sizeof req);
                    if (by_ids) {
                        gatherEmbIdsToXDec(R->emb_fp16, req.commit_path, T_run, (uint16_t *)xbuf.contents);
                    } else {
                        uint32_t emb_b = (uint32_t)(TP2_HID * T_run * 2);
                        int use_ex16 = (T_run == 16 && R->has_dyn_t8);
                        memcpy(shm->send_buf, ctrl->emb, emb_b);
                        uint64_t se = use_ex16 ? shmStartExchange16(shm, seq, emb_b) : shmStartExchange(shm, seq, emb_b);
                        memcpy(xbuf.contents, ctrl->emb, emb_b);
                        if (use_ex16) (void)shmWaitExchange16(shm, se);
                        else          (void)shmWaitExchange(shm, se);
                        shmRelease(shm, se);
                    }
                    runVerify64(q, P_use, P, P8, R, shm, seq, xbuf, mix_send, ctrl, &req, &resp, T_run);
                }
            } else if (req.op == TP2_OP_COMMIT) {
                int T_cm = (R->last_T > 0) ? R->last_T : R->T;
                if (req.count == 0 || (int)req.count > T_cm || req.p0 + (uint32_t)T_cm > R->Lmax) {
                    resp.status = -5;
                } else {
                    kaTouch();
                    double tc0 = now_us();
                    flushPendingCommit(q, P, P8, R);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    PipeT *P_cm = (T_cm == 8 && P8) ? P8 : P;
                    TreeGDNPrm tp; AttnPrm ap;
                    int32_t dummy_p[16] = {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
                    buildTreePrm(&tp, &ap, dummy_p, req.commit_path, (int)req.count, T_cm);
                    @autoreleasepool { commitRank64(q, P_cm, R, req.p0, &tp); }
                    shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                    resp.ms_commit = (float)((now_us() - tc0) / 1e3);
                    resp.status = 0;
                }
            } else if (req.op == TP2_OP_PREFILL64) {
                if (!R->has_pf64 || !P64 || req.count == 0 || req.count > TP2_PF_T || req.p0 + TP2_PF_T > R->Lmax) {
                    resp.status = -6;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    shmSendBulk(shm, seq, ctrl->xfer, (uint32_t)SHM_PF_BYTES);
                    memcpy(xbuf64.contents, ctrl->xfer, SHM_PF_BYTES);
                    runPrefill64(q, P64, R, shm, seq, xbuf64, mix_send64, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_PREFILL128) {
                if (!R->has_pf64 || !P64 || !pf128 || req.count <= TP2_PF_T || req.count > 2 * TP2_PF_T ||
                    req.p0 + 2 * TP2_PF_T > R->Lmax) {
                    resp.status = -7;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    shmSendBulk(shm, seq, ctrl->xfer, (uint32_t)(2 * SHM_PF_BYTES));
                    memcpy(pf128->xA.contents, ctrl->xfer, SHM_PF_BYTES);
                    memcpy(pf128->xB.contents, ctrl->xfer + SHM_PF_BYTES, SHM_PF_BYTES);
                    runPrefill128(q, P64, R, shm, seq, pf128, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_PREFILL256) {
                if (!R->has_pf64 || !P64 || !pf256 || req.count <= 3 * TP2_PF_T || req.count > 4 * TP2_PF_T ||
                    req.p0 + 4 * TP2_PF_T > R->Lmax) {
                    resp.status = -8;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    shmSendBulk(shm, seq, ctrl->xfer, (uint32_t)(4 * SHM_PF_BYTES));
                    for (int s = 0; s < 4; s++) memcpy(pf256->x[s].contents, ctrl->xfer + (size_t)s * SHM_PF_BYTES, SHM_PF_BYTES);
                    runPrefill256(q, P64, R, shm, seq, pf256, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_PREFILL384) {
                if (!R->has_pf64_2 || !P64 || !pf256 || req.count <= 5 * TP2_PF_T || req.count > 6 * TP2_PF_T ||
                    req.p0 + 6 * TP2_PF_T > R->Lmax) {
                    resp.status = -9;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    shmSendBulk(shm, seq, ctrl->xfer, (uint32_t)(6 * SHM_PF_BYTES));
                    for (int s = 0; s < 6; s++) memcpy(pf256->x[s].contents, ctrl->xfer + (size_t)s * SHM_PF_BYTES, SHM_PF_BYTES);
                    runPrefill384(q, P64, P128, R, shm, seq, pf256, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_PREFILL768) {
                int np = (int)((req.count + 127u) / 128u);
                if (!R->has_pf64_2 || !P128 || !pf256 || req.count <= 128u || req.count > 6u * 128u ||
                    req.p0 + (uint32_t)(np * 128) > R->Lmax) {
                    resp.status = -10;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    int np_a = (np > 3) ? 3 : np;
                    shmSendBulk(shm, seq, &req, sizeof req);
                    shmSendBulk(shm, seq, ctrl->xfer, (uint32_t)(np_a * 2 * SHM_PF_BYTES));
                    if (np > 3) {
                        int np_b = np - 3;
                        shmSendBulk(shm, seq, ctrl->xfer + (size_t)3 * 2 * SHM_PF_BYTES, (uint32_t)(np_b * 2 * SHM_PF_BYTES));
                    }
                    for (int p = 0; p < np; p++) memcpy(pf256->x128[p].contents, ctrl->xfer + (size_t)p * 2 * SHM_PF_BYTES, 2 * SHM_PF_BYTES);
                    req.flags |= 4u;
                    runPrefill384(q, P64, P128, R, shm, seq, pf256, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_PREFILL1024) {
                int np4 = (int)((req.count + 255u) / 256u);
                if (!R->has_pf64_4 || !P256 || !pf256 || req.count <= 256u || req.count > 4u * 256u ||
                    req.p0 + (uint32_t)(np4 * 256) > R->Lmax) {
                    resp.status = -11;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    uint32_t quad_b = (uint32_t)(4 * SHM_PF_BYTES);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    for (int p = 0; p < np4; p++) {
                        shmSendBulk(shm, seq, ctrl->xfer + (size_t)p * quad_b, quad_b);
                        memcpy(pf256->x256[p].contents, ctrl->xfer + (size_t)p * quad_b, quad_b);
                    }
                    runPrefill1024(q, P256, R, shm, seq, pf256, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_PREFILL2048) {
                int np8 = (int)((req.count + 511u) / 512u);
                int by_ids = (req.flags & TP2_PFLAG_IDS) != 0;
                int layer_start = (int)(req.layer & 0xFFu);
                int layer_end = (int)((req.layer >> 8) & 0xFFu);
                if (layer_end == 0) layer_end = R->n_layers;
                if (!R->has_pf64_8 || !P512 || !pf256 || req.count <= 512u || req.count > 8u * 512u ||
                    req.p0 + (uint32_t)(np8 * 512) > R->Lmax || (layer_start == 0 && by_ids && !R->emb_fp16) ||
                    layer_start < 0 || layer_start >= layer_end || layer_end > R->n_layers) {
                    resp.status = -12;
                } else {
                    flushPendingCommit(q, P, P8, R);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    if (layer_start == 0) {
                        if (by_ids) {
                            shmSendBulk(shm, seq, ctrl->xfer, req.count * 4u);
                            gatherEmbIdsToX512(R->emb_fp16, (const int32_t *)ctrl->xfer, req.count, pf256->x512, np8);
                        } else {
                            uint32_t half_b = (uint32_t)SHM_PF256_BYTES;
                            uint32_t oct_b = 2u * half_b;
                            for (int p = 0; p < np8; p++) {
                                const uint8_t *src = ctrl->xfer + (size_t)p * oct_b;
                                shmSendBulk(shm, seq, src, half_b);
                                shmSendBulk(shm, seq, src + half_b, half_b);
                                memcpy(pf256->x512[p].contents, src, oct_b);
                            }
                        }
                    }
                    runPrefill2048(q, P512, R, shm, seq, pf256, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_DRAFT_HEAD) {
                int r0_dh = (R->has_dyn_t8 && R->head_bind8 != NULL) || (R->T == 8 && R->head_bind != NULL);
                if (!r0_dh || req.count < 1u || req.count > 8u || req.flags < 1u || req.flags > 32u) {
                    resp.status = -13;
                } else {
                    shmSendBulk(shm, seq, &req, sizeof req);
                    runDraftHead8(R, shm, seq, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_DRAFT_SYNC) {
                if (!g_gd.ready) {
                    resp.status = -14;
                } else {
                    shmSendBulk(shm, seq, &req, sizeof req);
                    runDraftSync(R, shm, seq, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_DRAFT_STEP) {
                int r0_gd = 0;
                if (@available(macOS 26.0, *)) {
                    r0_gd = (g_gd.ready && g_m4.ready && (P8 != NULL || P->T == 8));
                }
                if (!r0_gd || req.count > 16u) {
                    resp.status = -15;
                } else {
                    shmSendBulk(shm, seq, &req, sizeof req);
                    runDraftStep(q, P, P8, R, shm, seq, mix_send, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_SET_SLOT) {
                if (req.layer >= (uint32_t)g_num_slots || req.count > g_max_slot_lmax) {
                    resp.status = -20;
                } else {
                    double ts0 = now_us();
                    shmSendBulk(shm, seq, &req, sizeof req);
                    int allow_shrink = (req.flags & TP2_SLOT_ALLOW_SHRINK) ? 1 : 0;
                    int rc0 = selectSlot(dev, q, P, P8, R, (int)req.layer, req.count, req.p0, allow_shrink);
                    shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                    resp.status = (rc0 == 0 && ack == 0xA5A50001u) ? 0 : -21;
                    resp.Lmax = R->Lmax;
                    resp.ms_total = (float)((now_us() - ts0) / 1e3);
                }
            } else if (req.op == TP2_OP_CLONE_SLOT) {
                int src = (int)req.layer;
                int dst = (int)(req.flags & 0xFFu);
                int use_sys = (req.flags & TP2_CLONE_USE_SYS) ? 1 : 0;
                if (src < 0 || src >= g_num_slots || dst < 0 || dst >= g_num_slots || src == dst ||
                    req.count > g_slots[src].Lmax || req.p0 > g_max_slot_lmax) {
                    resp.status = -22;
                } else {
                    double tc0 = now_us();
                    shmSendBulk(shm, seq, &req, sizeof req);
                    int rc0 = cloneSlot(dev, q, P, P8, R, src, dst, req.count, req.p0, use_sys);
                    shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                    resp.status = (rc0 == 0 && ack == 0xA5A50001u) ? 0 : -23;
                    resp.Lmax = g_slots[dst].Lmax;
                    resp.ms_total = (float)((now_us() - tc0) / 1e3);
                }
            } else if (req.op == TP2_OP_FREE_SLOT) {
                if (req.layer >= (uint32_t)g_num_slots) {
                    resp.status = -24;
                } else {
                    shmSendBulk(shm, seq, &req, sizeof req);
                    int rc0 = freeSlotKv(q, P, P8, R, (int)req.layer);
                    shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                    resp.status = (rc0 == 0 && ack == 0xA5A50001u) ? 0 : -25;
                    resp.Lmax = R->Lmax;
                }
            } else if (req.op == TP2_OP_SAVE_SYS) {
                if (req.layer >= (uint32_t)g_num_slots) {
                    resp.status = -26;
                } else {
                    double ts0 = now_us();
                    shmSendBulk(shm, seq, &req, sizeof req);
                    int rc0 = saveSysSnap(q, P, P8, R, (int)req.layer, req.count);
                    shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                    resp.status = (rc0 == 0 && ack == 0xA5A50001u) ? 0 : -27;
                    resp.ms_total = (float)((now_us() - ts0) / 1e3);
                }
            } else if (req.op == TP2_OP_VERIFY_BATCH2) {
                int sa = (int)(req.layer & 0xFFu), sb = (int)((req.layer >> 8) & 0xFFu);
                int r0_b2 = 0;
                if (@available(macOS 26.0, *)) r0_b2 = (g_num_slots > 1 && R->T == 16 && P8 != NULL && g_m4.ready && R->head_bind != NULL);
                if (!r0_b2 || sa >= g_num_slots || sb >= g_num_slots || sa == sb ||
                    g_slots[sa].Lmax == 0u || g_slots[sb].Lmax == 0u ||
                    req.p0 + 8u > g_slots[sa].Lmax || req.count + 8u > g_slots[sb].Lmax) {
                    resp.status = -28;
                } else {
                    int by_ids = ((req.flags & TP2_VFLAG_EMB_IDS) != 0) && (R->emb_fp16 != NULL);
                    if (!by_ids) req.flags &= ~TP2_VFLAG_EMB_IDS;
                    shmSendBulk(shm, seq, &req, sizeof req);
                    if (by_ids) {
                        gatherEmbIdsToXDec(R->emb_fp16, req.commit_path, 16, (uint16_t *)xbuf.contents);
                    } else {
                        uint32_t emb_b = (uint32_t)(TP2_HID * 16 * 2);
                        int use_ex16 = R->has_dyn_t8;
                        memcpy(shm->send_buf, ctrl->emb, emb_b);
                        uint64_t se = use_ex16 ? shmStartExchange16(shm, seq, emb_b) : shmStartExchange(shm, seq, emb_b);
                        memcpy(xbuf.contents, ctrl->emb, emb_b);
                        if (use_ex16) (void)shmWaitExchange16(shm, se);
                        else          (void)shmWaitExchange(shm, se);
                        shmRelease(shm, se);
                    }
                    runVerifyBatch2(q, P, P8, R, shm, seq, xbuf, mix_send, ctrl, &req, &resp);
                }
            } else if (req.op == TP2_OP_COMMIT_BATCH2) {
                int sa = (int)(req.layer & 0xFFu), sb = (int)((req.layer >> 8) & 0xFFu);
                int lenA = (int)(req.flags & 0xFFu), lenB = (int)((req.flags >> 8) & 0xFFu);
                if (sa >= g_num_slots || sb >= g_num_slots || sa == sb || lenA > 8 || lenB > 8 ||
                    (lenA > 0 && req.p0 + 8u > g_slots[sa].Lmax) || (lenB > 0 && req.count + 8u > g_slots[sb].Lmax)) {
                    resp.status = -29;
                } else {
                    kaTouch();
                    double tc0 = now_us();
                    flushPendingCommit(q, P, P8, R);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    TreeGDNPrm tpA, tpB; AttnPrm apA, apB;
                    int32_t dummy_p[16] = {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
                    if (lenA > 0) buildTreePrm(&tpA, &apA, dummy_p, req.commit_path,     lenA, 8);
                    if (lenB > 0) buildTreePrm(&tpB, &apB, dummy_p, req.commit_path + 8, lenB, 8);
                    @autoreleasepool { commitSlotPairM4(q, P8, R, sa, req.p0, &tpA, lenA > 0, sb, req.count, &tpB, lenB > 0); }
                    shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                    resp.ms_commit = (float)((now_us() - tc0) / 1e3);
                    resp.status = 0;
                }
            } else if (req.op == TP2_OP_VERIFY_BATCH4) {
                Tp2Batch4VerifyHdr hdr;
                memcpy(&hdr, ctrl->xfer, sizeof hdr);
                int B = (int)req.count;
                int ok = (g_P32 != NULL && R->pure_gpu_ffn && xbuf64 != nil && mix_send64 != nil &&
                          R->emb_fp16 != NULL && B >= 2 && B <= 4 && g_m4.ready && R->head_bind != NULL);
                for (int b = 0; ok && b < B; b++) {
                    uint32_t sid = hdr.slot_ids[b];
                    if (sid >= (uint32_t)g_num_slots || g_slots[sid].Lmax == 0u || hdr.p0[b] + 8u > g_slots[sid].Lmax) ok = 0;
                }
                if (!ok) {
                    resp.status = -30;
                } else {
                    shmSendBulk(shm, seq, &req, sizeof req);
                    shmSendBulk(shm, seq, &hdr, sizeof hdr);
                    gatherEmbIdsToXDec(R->emb_fp16, hdr.token_ids, 32, (uint16_t *)xbuf64.contents);
                    runVerifyBatch4(q, g_P32, P, P8, R, shm, seq, xbuf64, mix_send64, mix_send, ctrl, &req, &hdr, &resp);
                }
            } else if (req.op == TP2_OP_DRAFT_BATCH) {
                Tp2BatchDraftHdr hdr;
                memcpy(&hdr, ctrl->xfer, sizeof hdr);
                int B = (int)req.count;
                int ok = (g_gd.ready && g_gd.b_ready && g_P32 != NULL && P8 != NULL && g_m4.ready &&
                          R->head_bind != NULL && R->emb_fp16 != NULL && B >= 2 && B <= 4);
                for (int b = 0; ok && b < B; b++) {
                    if (hdr.slot_ids[b] >= (uint32_t)g_num_slots) ok = 0;
                }
                if (!ok) {
                    resp.status = -31;
                } else {
                    shmSendBulk(shm, seq, &req, sizeof req);
                    shmSendBulk(shm, seq, &hdr, sizeof hdr);
                    runDraftBatch(q, P, P8, g_P32, R, shm, seq, mix_send, mix_send64, ctrl, &req, &hdr, &resp);
                }
            } else if (req.op == TP2_OP_QUIT) {
                shmSendBulk(shm, seq, &req, sizeof req);
                shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                resp.status = 0;
                quit_all = 1;
            } else {
                resp.status = -99;
            }

            if (sock_send_exact(cli, &resp, sizeof resp) != 0) break;
        }
        close(cli);
        printf("WORKER R0: client disconnected\n"); fflush(stdout);
    }

    if (!quit_all) {
        Tp2Req qreq; memset(&qreq, 0, sizeof qreq); qreq.op = TP2_OP_QUIT;
        shmSendBulk(shm, seq, &qreq, sizeof qreq);
        uint32_t ack = 0; shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
    }
    close(lfd);
    unlink(sockPath);
    munmap(ctrl, sizeof(Tp2CtrlShm));
    shm_unlink(ctrlShmName);
    printf("WORKER R0: exiting cleanly.\n"); fflush(stdout);
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGTERM, on_sig);
    signal(SIGINT, on_sig);
    mach_timebase_info(&g_tb);

    if (argc >= 2 && !strcmp(argv[1], "--delete-cache")) {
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

    int rank = -1, T = 8, n_layers = TP2_NLAYERS, allow_pf64 = 1, num_slots = 1;
    uint32_t Lmax = 98304;
    const char *metalPath = NULL, *modelDir = NULL, *shmName = NULL, *drafterDir = NULL;
    const char *sockPath = "/tmp/tp2_worker_r0.sock";
    const char *ctrlShmName = "/tp2_ctrl_r0";
    const char *benchPfCsv = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rank") && i + 1 < argc) rank = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--metal") && i + 1 < argc) metalPath = argv[++i];
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) modelDir = argv[++i];
        else if (!strcmp(argv[i], "--drafter") && i + 1 < argc) drafterDir = argv[++i];
        else if (!strcmp(argv[i], "--shm") && i + 1 < argc) shmName = argv[++i];
        else if (!strcmp(argv[i], "--T") && i + 1 < argc) T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--slots") && i + 1 < argc) num_slots = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) n_layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--Lmax") && i + 1 < argc) Lmax = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sock") && i + 1 < argc) sockPath = argv[++i];
        else if (!strcmp(argv[i], "--ctrl-shm") && i + 1 < argc) ctrlShmName = argv[++i];
        else if (!strcmp(argv[i], "--bench-pf") && i + 1 < argc) benchPfCsv = argv[++i];
        else if (!strcmp(argv[i], "--no-prefill64")) allow_pf64 = 0;
        else die("unknown arg %s", argv[i]);
    }
    if (rank != 0 && rank != 1) die("need --rank 0|1");
    if (!metalPath || !modelDir || !shmName) die("need --metal, --model, --shm");
    if (T != 8 && T != 16) die("--T must be 8 or 16");
    if (num_slots < 1 || num_slots > (int)TP2_MAX_SLOTS) die("--slots must be 1..%u", TP2_MAX_SLOTS);
    if (n_layers <= 0 || n_layers > TP2_NLAYERS || (n_layers % 8) != 0) die("--layers must be 8,16,...,64");
    g_num_slots = num_slots;
    g_max_slot_lmax = Lmax;

    // Wait for tp2_rdma_helper POSIX SHM
    int sfd = -1;
    for (int k = 0; k < 600; k++) { sfd = shm_open(shmName, O_RDWR, 0600); if (sfd >= 0) break; usleep(50000); }
    if (sfd < 0) die("shm_open %s: %s", shmName, strerror(errno));
    Tp2Shm *shm = (Tp2Shm *)mmap(NULL, sizeof(Tp2Shm), PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    close(sfd);
    if (shm == MAP_FAILED) die("mmap shm failed");
    double tw_ready = now_us();
    while (!atomic_load_explicit(&shm->ready, memory_order_acquire)) {
        if (g_sig_stop) die("interrupted waiting for helper");
        if (now_us() - tw_ready > 60e6) die("timeout (60s) waiting for helper shm->ready");
        usleep(10000);
    }
    uint64_t seq = 0;

    loadCAI();
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueueWithMaxCommandBufferCount:256];
    NSError *merr = nil;
    NSString *metalSrc = [NSString stringWithContentsOfFile:@(metalPath) encoding:NSUTF8StringEncoding error:&merr];
    if (!metalSrc) die("read metal %s: %s", metalPath, merr.localizedDescription.UTF8String);

    printMem("worker_before_load");
    PipeT P; initPipeT(dev, metalSrc, T, &P);
    Rank64 *R = calloc(1, sizeof(Rank64));
    uint32_t init_Lmax = (g_num_slots > 1 && Lmax > 8192u) ? 8192u : Lmax;
    loadRank64(dev, @(modelDir), rank, T, n_layers, init_Lmax, allow_pf64, P.dummy, R);
    if (R->T != T) {
        T = R->T;
        initPipeT(dev, metalSrc, T, &P);
    }

    const char *prof_env = getenv("TP2_PROFILE");
    if (prof_env) g_prof = atoi(prof_env);
    const char *f8_env = getenv("TP2_FP8_ATTN");
    if (f8_env) g_fp8_attn = (atoi(f8_env) != 0);
    const char *pfq6_env = getenv("TP2_PF_Q6");
    if (pfq6_env) g_pf_q6 = (atoi(pfq6_env) != 0);
    const char *tk_env = getenv("TP2_ATTN_TK");
    if (tk_env) {
        uint32_t v = (uint32_t)atoi(tk_env);
        if (v == 512u || v == 1024u || v == 2048u) g_attn_tk = v;
    }
    const char *tg_env = getenv("TP2_PF_TGPU");
    if (tg_env) g_pf_tgpu = (atoi(tg_env) == 64) ? 64 : 128;
    const char *np_env = getenv("TP2_PF_PAIRS");
    if (np_env) {
        int v = atoi(np_env);
        if (v >= 3 && v <= 6) g_pf_pairs = v;
    }
    const char *dp_env = getenv("TP2_PF_DEPTH");
    if (dp_env) g_pf_depth = atoi(dp_env);
    const char *se_env = getenv("TP2_SPIN_EVENT");
    if (se_env) g_spin_ev = (atoi(se_env) != 0);
    const char *pc_env = getenv("TP2_PRECOMMIT");
    if (pc_env) g_precommit = (atoi(pc_env) != 0);
    const char *d1_env = getenv("TP2_DENSE_1P");
    if (d1_env) g_dense_1p = (atoi(d1_env) != 0);
    const char *m4_env = getenv("TP2_MTL4");
    if (m4_env) g_use_mtl4 = (atoi(m4_env) != 0);
    const char *ka_env = getenv("TP2_KA");
    if (ka_env) g_ka_mode = atoi(ka_env);
    const char *kan_env = getenv("TP2_KA_N");
    if (kan_env) { int v = atoi(kan_env); if (v >= 50) g_ka_n = (uint32_t)v; }
    const char *dsg_env = getenv("TP2_DRAFT_SG");
    if (dsg_env) g_draft_sg = atoi(dsg_env);
    const char *pkv_env = getenv("TP2_PRE_KV");
    if (pkv_env) g_pre_kv = (atoi(pkv_env) != 0);
    const char *f2_env = getenv("TP2_FFN_2SG");
    if (f2_env) g_ffn_2sg = atoi(f2_env);
    const char *ms_env = getenv("TP2_MIX_SG");
    if (ms_env) g_mix_sg = atoi(ms_env);
    const char *r20_env = getenv("TP2_R20");
    if (r20_env) g_r20 = (atoi(r20_env) != 0);
    const char *t32_env = getenv("TP2_T32_MODE");
    if (t32_env) g_t32_4sg = atoi(t32_env);
    const char *q8_env = getenv("TP2_RDMA_Q8");
    if (q8_env) g_rdma_q8 = atoi(q8_env);
    const char *sp_env = getenv("TP2_T32_SP");
    if (sp_env) { int v = atoi(sp_env); if (v == 4 || v == 8 || v == 16) g_t32_sp = (uint32_t)v; }
    const char *icm_env = getenv("TP2_INLINE_CM4");
    if (icm_env) g_inline_cm4 = (atoi(icm_env) != 0);
    const char *q8t_env = getenv("TP2_Q8_THREADS");
    if (q8t_env) { int v = atoi(q8t_env); if (v >= 1 && v <= 4) g_q8_threads = v; }

    PipeT P8, P32, P64, P128, P256, P512;
    PipeT *P8p = NULL, *P32p = NULL, *P64p = NULL, *P128p = NULL, *P256p = NULL, *P512p = NULL;
    if (R->has_dyn_t8) {
        initPipeT(dev, metalSrc, 8, &P8);
        P8p = &P8;
    }
    if (g_num_slots > 1 && R->T == 16 && R->has_dyn_t8) {
        initPipeT(dev, metalSrc, 32, &P32);
        P32p = &P32;
        g_P32 = P32p;
    }
    Pf128Bufs pf128 = {0};
    Pf128Bufs *pf128p = NULL;
    Pf256Bufs pf256 = {0};
    Pf256Bufs *pf256p = NULL;
    id<MTLBuffer> xbuf64 = nil, mix_send64 = nil;
    if (R->has_pf64) {
        initPipeT(dev, metalSrc, TP2_PF_T, &P64);
        P64p = &P64;
        if (R->has_pf64_2) {
            initPipeT(dev, metalSrc, 128, &P128);
            P128p = &P128;
        }
        if (R->has_pf64_4) {
            initPipeT(dev, metalSrc, 256, &P256);
            P256p = &P256;
        }
        if (R->has_pf64_8) {
            initPipeT(dev, metalSrc, 512, &P512);
            P512p = &P512;
        }
        mix_send64 = [dev newBufferWithBytesNoCopy:shm->pf_send_buf length:SHM_PF_BYTES
                                           options:MTLResourceStorageModeShared deallocator:nil];
        if (!mix_send64) die("newBufferWithBytesNoCopy on shm->pf_send_buf failed");
        xbuf64 = allocBuf(dev, (size_t)SHM_PF_BYTES);
        pf128.xA  = xbuf64;
        pf128.xB  = allocBuf(dev, (size_t)SHM_PF_BYTES);
        pf128.mA  = allocBuf(dev, (size_t)SHM_PF_BYTES);
        pf128.mB  = allocBuf(dev, (size_t)SHM_PF_BYTES);
        pf128.fA  = P64.ffn_y16;
        pf128.fB  = allocBuf(dev, (size_t)SHM_PF_BYTES);
        pf128.csA = P64.cs;
        pf128.csB = allocBuf(dev, (size_t)TP2_PF_T * 64 * 2 * 4);
        pf128p = &pf128;

        // Share streams 0..1 with pf128, allocate streams 2..5 (+8.4 MB Metal + 3.8 MB host ane_y_tmp[6])
        pf256.x[0] = pf128.xA; pf256.x[1] = pf128.xB;
        pf256.m[0] = pf128.mA; pf256.m[1] = pf128.mB;
        pf256.f[0] = pf128.fA; pf256.f[1] = pf128.fB;
        pf256.cs[0] = pf128.csA; pf256.cs[1] = pf128.csB;
        for (int s = 2; s < 6; s++) {
            pf256.x[s] = allocBuf(dev, (size_t)SHM_PF_BYTES);
            pf256.m[s] = allocBuf(dev, (size_t)SHM_PF_BYTES);
            pf256.f[s] = allocBuf(dev, (size_t)SHM_PF_BYTES);
            pf256.cs[s] = allocBuf(dev, (size_t)TP2_PF_T * 64 * 2 * 4);
        }
        for (int s = 0; s < 6; s++) {
            if (posix_memalign((void **)&pf256.ane_y_tmp[s], 64, SHM_PF_BYTES) != 0) die("posix_memalign ane_y_tmp");
        }
        if (R->has_pf64_2) {
            for (int p = 0; p < 6; p++) {
                pf256.x128[p]  = allocBuf(dev, (size_t)2 * SHM_PF_BYTES);
                pf256.m128[p]  = allocBuf(dev, (size_t)2 * SHM_PF_BYTES);
                pf256.f128[p]  = allocBuf(dev, (size_t)2 * SHM_PF_BYTES);
                pf256.cs128[p] = allocBuf(dev, (size_t)128 * 64 * 2 * 4);
                if (p < 3 && posix_memalign((void **)&pf256.ane_y128[p], 64, 2 * SHM_PF_BYTES) != 0) die("posix_memalign ane_y128");
            }
        }
        if (R->has_pf64_4) {
            for (int p = 0; p < 4; p++) {
                pf256.x256[p]  = allocBuf(dev, (size_t)4 * SHM_PF_BYTES);
                pf256.m256[p]  = allocBuf(dev, (size_t)4 * SHM_PF_BYTES);
                pf256.f256[p]  = allocBuf(dev, (size_t)4 * SHM_PF_BYTES);
                pf256.cs256[p] = allocBuf(dev, (size_t)256 * 64 * 2 * 4);
            }
        }
        if (R->has_pf64_8) {
            int n_zc = 0;
            for (int p = 0; p < 8; p++) {
                void *ax = CAI.buf_addr(R->ane_x64_8[p]);
                if (R->ane_xst64_8 == 512 && (((uintptr_t)ax) & 16383u) == 0u) {
                    pf256.x512[p] = [dev newBufferWithBytesNoCopy:ax length:(size_t)8 * SHM_PF_BYTES
                                                          options:MTLResourceStorageModeShared deallocator:nil];
                }
                if (pf256.x512[p]) n_zc++;
                else pf256.x512[p] = allocBuf(dev, (size_t)8 * SHM_PF_BYTES);
                pf256.m512[p]  = allocBuf(dev, (size_t)8 * SHM_PF_BYTES);
                pf256.f512[p]  = allocBuf(dev, (size_t)8 * SHM_PF_BYTES);
                pf256.cs512[p] = allocBuf(dev, (size_t)512 * 64 * 2 * 4);
            }
            printf("WORKER R%d: x512 zero-copy on ANE IOSurface = %d/8 (xst=%lld)\n", rank, n_zc, (long long)R->ane_xst64_8);
            fflush(stdout);
        }
        pf128.ane_yA = pf256.ane_y_tmp[0];
        pf128.ane_yB = pf256.ane_y_tmp[1];
        pf256p = &pf256;
        aneWorkerStart();
    }
    if (!drafterDir) drafterDir = getenv("TP2_DRAFTER_DIR");
    if (drafterDir && drafterDir[0]) {
        loadGpuDrafter(dev, @(drafterDir), rank, &g_gd);
        if (!g_ane_started) aneWorkerStart();
    }
    initSlots(dev, R);
    printMem("worker_after_load");

    id<MTLBuffer> mix_send = [dev newBufferWithBytesNoCopy:shm->send_buf length:SHM_SLOT_BYTES
                                                   options:MTLResourceStorageModeShared deallocator:nil];
    if (!mix_send) die("newBufferWithBytesNoCopy on shm->send_buf failed");
    id<MTLBuffer> xbuf = allocBuf(dev, (size_t)TP2_HID * T * 2);
    initM4Verify(dev, R, &P, P8p, P32p, xbuf, mix_send, xbuf64, mix_send64);

    id<MTLCommandQueue> kaQ = [dev newCommandQueue];
    KAArgs ka = {kaQ, P.ka_spin, P.ka_buf};
    atomic_store(&g_ka_stop, 0);
    atomic_store(&g_ka_until_us, 0);
    pthread_t kat; pthread_create(&kat, NULL, kaThread, &ka);

    if (benchPfCsv) runBenchPF256(q, P64p, P128p, R, shm, &seq, pf256p, benchPfCsv);
    else if (rank == 0) runRank0Loop(dev, q, &P, P8p, P64p, P128p, P256p, P512p, R, shm, &seq, xbuf, mix_send, xbuf64, mix_send64, pf128p, pf256p, sockPath, ctrlShmName);
    else runRank1Loop(dev, q, &P, P8p, P64p, P128p, P256p, P512p, R, shm, &seq, xbuf, mix_send, xbuf64, mix_send64, pf128p, pf256p);

    shmQuit(shm, &seq);
    aneWorkerStop();
    for (int s = 0; s < 6; s++) free(pf256.ane_y_tmp[s]);
    for (int p = 0; p < 3; p++) free(pf256.ane_y128[p]);
    atomic_store_explicit(&g_ka_stop, 1, memory_order_release);
    pthread_mutex_lock(&g_ka_mu);
    pthread_cond_broadcast(&g_ka_cv);
    pthread_mutex_unlock(&g_ka_mu);
    pthread_join(kat, NULL);
    munmap(shm, sizeof(Tp2Shm));
    if (R->emb_mmap) munmap(R->emb_mmap, R->emb_mmap_len);
    free(R);
    return 0;
}
