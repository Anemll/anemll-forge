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

static inline void add3AndPackANEInv(_Float16 *x, const _Float16 *r0, const _Float16 *r1,
                                     _Float16 *dst_ane, int64_t sc, float *inv, int T) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    if (T == 8) {
        for (int c = 0; c < TP2_HID; c++) {
            size_t o = (size_t)c * 8u;
            float16x8_t v = vaddq_f16(vld1q_f16((const float16_t *)(x + o)),
                                      vaddq_f16(vld1q_f16((const float16_t *)(r0 + o)),
                                                vld1q_f16((const float16_t *)(r1 + o))));
            vst1q_f16((float16_t *)(x + o), v);
            vst1q_f16((float16_t *)(dst_ane + (size_t)c * sc), v);
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(v)), hi = vcvt_f32_f16(vget_high_f16(v));
            s0 = vfmaq_f32(s0, lo, lo); s1 = vfmaq_f32(s1, hi, hi);
        }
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
        for (int c = 0; c < TP2_HID; c++) {
            size_t o = (size_t)c * 8u;
            float16x8_t v = vaddq_f16(vld1q_f16((const float16_t *)(x + o)),
                                      vaddq_f16(vld1q_f16((const float16_t *)(r0 + o)),
                                                vld1q_f16((const float16_t *)(r1 + o))));
            vst1q_f16((float16_t *)(x + o), v);
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(v)), hi = vcvt_f32_f16(vget_high_f16(v));
            s0 = vfmaq_f32(s0, lo, lo); s1 = vfmaq_f32(s1, hi, hi);
        }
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

static inline void sumAneAndGpuFFN(const _Float16 *y_ane, int64_t sc, const _Float16 *y_gpu, _Float16 *dst, int T) {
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

static inline void f16x64_to_f32_S(const uint16_t *src_f16, float *dst_f32, size_t n) {
    float32x4_t inv64 = vdupq_n_f32(1.0f / 64.0f);
    for (size_t i = 0; i < n; i += 4) {
        float16x4_t h = vld1_f16((const float16_t *)(src_f16 + i));
        vst1q_f32(dst_f32 + i, vmulq_f32(vcvt_f32_f16(h), inv64));
    }
}

static inline void f32_S_to_f16x64(const float *src_f32, uint16_t *dst_f16, size_t n) {
    float32x4_t mul64 = vdupq_n_f32(64.0f);
    for (size_t i = 0; i < n; i += 4) {
        float32x4_t v = vmulq_f32(vld1q_f32(src_f32 + i), mul64);
        vst1_f16((float16_t *)(dst_f16 + i), vcvt_f16_f32(v));
    }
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

typedef struct { id<MTLBuffer> idx, lut, sc, lra, lrb; uint32_t O, K, R_LR, is_scalar; } VQProj;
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

typedef struct {
    int rank;
    int T;
    int n_layers;       // default 64; --layers N (8, 16, ..., 64) for fast 1-chunk go/no-go!
    int n_chunks;       // n_layers / 8
    int has_decode;     // 1 if ffn_L0_T{T} exists (0 on prefill-only --entries pf64 test packages)
    int has_dyn_t8;     // 1 if T==16 AND ffn_L0_T8 + head_T8 also loaded for dynamic per-cycle T=8/T=16!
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
            R->L[i].S  = allocBuf(dev, 24 * 128 * 128 * 4);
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
        loadVQ2x64PreTiled(dev, d, @"ffn_gate", F_gpu, TP2_HID, dummy, &R->L[i].ffn_g);
        loadVQ2x64PreTiled(dev, d, @"ffn_up",   F_gpu, TP2_HID, dummy, &R->L[i].ffn_u);
        loadVQ2x64PreTiled(dev, d, @"ffn_down", TP2_HID, F_gpu, dummy, &R->L[i].ffn_d);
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
            memset(R->L[i].CS.contents, 0, R->L[i].CS.length);
            memset(R->L[i].S.contents, 0, R->L[i].S.length);
        } else if (scrub_kv) {
            memset(R->L[i].K8.contents, 0, R->L[i].K8.length);
            memset(R->L[i].KS.contents, 0, R->L[i].KS.length);
            memset(R->L[i].V8.contents, 0, R->L[i].V8.length);
            memset(R->L[i].VS.contents, 0, R->L[i].VS.length);
            memset(R->L[i].Vf.contents, 0, R->L[i].Vf.length);
        }
    }
}

static int g_fp8_attn = 1; // TP2_FP8_ATTN=1 (default): 48-TG FP8xFP8 prefill PV (-12 ms at 28K)
static uint32_t g_attn_tk = 0u; // TP2_ATTN_TK=512|1024|2048 (0 = auto: 1024 for T=256, 2048 for T<=128)
static int g_pf_tgpu = 128; // TP2_PF_TGPU=128 (default: 1.73x faster T=128 GPU mixer!), 64 = T=64 fallback
static int g_pf_pairs = 3;  // TP2_PF_PAIRS=3..6 for bench-pf deep cross-layer pipeline (3=384, 6=768 tok!)
static int g_pf_depth = 0;  // TP2_PF_DEPTH=0 (auto: NP-2 for NP>=4, NP-1 for NP=3)

// ---- Metal 4.1 Pipelines + Scratch ---------------------------------------------------------------------------------
typedef struct {
    int T;
    id<MTLComputePipelineState> rmsnorm, fwht, vq2x16, lut4, vq2x64, ffn_sm, i8, dsk, skr;
    id<MTLComputePipelineState> dec_rinv, dec_rfw, dec_fwk, dec_gnfw, dec_swfw, g_conv_qkv;
    id<MTLComputePipelineState> g_conv, g_conv_c, g_qkv, g_gates, g_rec, g_rec_c, g_norm;
    id<MTLComputePipelineState> a_prep, a_attn, a_comb, a_comp, ka_spin;
    // T=64 prefill-only fused glue & FlashAttention pipelines
    id<MTLComputePipelineState> pf_rp3, pf_rfw4, pf_rfw8, pf_gnf4, pf_swf4, pf_fw4;
    id<MTLComputePipelineState> pf_gc, pf_gg, pf_gr, pf_aqk, pf_asm, pf_apv, pf_asm_f8, pf_apv_f8, pf_apv_f8_m, pf_amg;
    id<MTLBuffer> h32, h16, hrot, qkv_or_qg, z_or_kp, vp, ab_out, conv, qh, vh, beta, o_raw;
    id<MTLBuffer> on, orot, part[3], tr32[3], tr16[3], Q8, QS, OP, MP, LP, cs, dummy, dec_inv;
    id<MTLBuffer> ffn_g32, ffn_u32, ffn_a32, ffn_arot, ffn_y16, ka_buf;
    // T=64 prefill-only scratch
    id<MTLBuffer> pf_rms_p, pf_out32, pf_kh, pf_dec, pf_Sc, pf_P8, pf_stt, pf_sta, pf_stb, pf_Ot, pf_Oa;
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
    P->a_prep   = mkP(dev, lib, @"attn_prepT_i8");
    P->ka_spin  = mkP(dev, lib, @"ka_spin");

    int is_pf = (T >= TP2_PF_T);
    if (!is_pf) {
        P->dec_rfw    = mkP(dev, lib, @"rms_fwht_dec4");
        P->dec_fwk    = mkP(dev, lib, @"fwht_kron_dec4");
        P->dec_gnfw   = mkP(dev, lib, @"gdn_norm_fwht_dec");
        P->dec_swfw   = mkP(dev, lib, @"swiglu_fwht_dec4");
        P->g_conv_qkv = mkP(dev, lib, @"gdn_conv_qkv_dec");
        P->g_conv     = mkP(dev, lib, @"gdn_convT_tree");
        P->g_conv_c = mkP(dev, lib, @"gdn_conv_commit");
        P->g_qkv    = mkP(dev, lib, @"gdn_qkvT");
        P->g_gates  = mkP(dev, lib, @"gdn_gatesT");
        P->g_rec    = mkP(dev, lib, @"gdn_recT_tree");
        P->g_rec_c  = mkP(dev, lib, @"gdn_state_commit");
        P->g_norm   = mkP(dev, lib, @"gdn_normT");
        P->a_attn   = mkP(dev, lib, @"dec_attn_r4_tp2_T");
        P->a_comb   = mkP(dev, lib, @"attn_combine_gateT");
        P->a_comp   = mkP(dev, lib, @"attn_compact_kv");
    } else {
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
    P->vh = allocBuf(dev, (size_t)24 * T * 128 * 4);
    P->beta = allocBuf(dev, (size_t)24 * T * 4);
    P->o_raw = allocBuf(dev, (size_t)24 * T * 128 * 4);
    P->on = allocBuf(dev, (size_t)3072 * T * 4);
    P->orot = allocBuf(dev, (size_t)3072 * T * 2);
    for (int s = 0; s < 3; s++) {
        P->part[s] = allocBuf(dev, (size_t)8 * 192 * T * 4);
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
        P->dec_inv = allocBuf(dev, 64);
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
        P->pf_Ot    = allocBuf(dev, nrows * 256u * 4u);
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
static void encVQ2x16Body(id<MTLComputeCommandEncoder> e, PipeT *P, int s, VQProj *pr, id<MTLBuffer> x, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    [e setComputePipelineState:pr->is_scalar ? P->lut4 : P->vq2x16];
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

    if (!L->is_attn) {
        encDense1(e, P, 0, L->qkv.lrb, P->hrot, L->qkv.R_LR, TP2_HID, 8);
        encDense1(e, P, 1, L->z.lrb,   P->hrot, L->z.R_LR,   TP2_HID, 8);
        encDense1(e, P, 2, L->ab,      P->h16,  64,          TP2_HID, 8);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->qkv.R_LR, 8, 1);
        encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->z.R_LR,   8, 1);
        encDense2(e, P, 2, P->ab_out,  P->dummy,   64,          8, 0);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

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
        [e setBytes:tp length:sizeof(*tp) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->g_rec];
        [e setBuffer:P->qh offset:0 atIndex:0]; [e setBuffer:L->pend_kh offset:0 atIndex:1]; [e setBuffer:P->vh offset:0 atIndex:2];
        [e setBuffer:L->pend_dec offset:0 atIndex:3]; [e setBuffer:P->beta offset:0 atIndex:4];
        [e setBuffer:L->S offset:0 atIndex:5]; [e setBuffer:P->o_raw offset:0 atIndex:6]; [e setBuffer:L->pend_U offset:0 atIndex:7];
        [e setBytes:tp length:sizeof(*tp) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->dec_gnfw];
        [e setBuffer:P->o_raw offset:0 atIndex:0]; [e setBuffer:P->z_or_kp offset:0 atIndex:1];
        [e setBuffer:L->nw offset:0 atIndex:2]; [e setBuffer:L->rot_out offset:0 atIndex:3];
        [e setBuffer:P->orot offset:0 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(3, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense1(e, P, 0, L->out.lrb, P->orot, L->out.R_LR, 3072, 6);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->out.R_LR, 6, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encVQ2x16Body(e, P, 0, &L->out, P->orot, P->dummy, out_f16, 1);
    } else {
        encDense1(e, P, 0, L->q.lrb, P->hrot, L->q.R_LR, TP2_HID, 8);
        encDense1(e, P, 1, L->k.lrb, P->hrot, L->k.R_LR, TP2_HID, 8);
        encDense1(e, P, 2, L->v.lrb, P->hrot, L->v.R_LR, TP2_HID, 8);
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
        [e setBuffer:L->Vf offset:0 atIndex:15];
        [e dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        AttnPrm ap = *ap_in;
        uint32_t n = p0 + (uint32_t)T;
        uint32_t ck = (n <= 1024) ? 256 : ((n <= 4096) ? 1024 : 2048);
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
    uint32_t wh0 = 0u;
    [e setComputePipelineState:P->dec_rfw];
    [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:L->ln2 offset:0 atIndex:1]; [e setBuffer:L->rot_mlp_in offset:0 atIndex:2];
    [e setBuffer:P->dec_inv offset:0 atIndex:3]; [e setBuffer:P->hrot offset:0 atIndex:4]; [e setBuffer:P->h16 offset:0 atIndex:5];
    [e setBytes:&wh0 length:4 atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(5, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (L->ffn_g.R_LR > 0) {
        encDense1(e, P, 0, L->ffn_g.lrb, P->hrot, L->ffn_g.R_LR, TP2_HID, 8);
        encDense1(e, P, 1, L->ffn_u.lrb, P->hrot, L->ffn_u.R_LR, TP2_HID, 8);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->ffn_g.R_LR, 8, 1);
        encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->ffn_u.R_LR, 8, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    encVQ2x64Body(e, P, 0, &L->ffn_g, P->hrot, P->ffn_g32, P->dummy, 0);
    encVQ2x64Body(e, P, 1, &L->ffn_u, P->hrot, P->ffn_u32, P->dummy, 0);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:P->dec_swfw];
    [e setBuffer:P->ffn_g32 offset:0 atIndex:0]; [e setBuffer:P->ffn_u32 offset:0 atIndex:1];
    [e setBuffer:L->rot_mlp_mid_gpu offset:0 atIndex:2]; [e setBuffer:P->ffn_arot offset:0 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(L->F_gpu / 1024, (NSUInteger)(T / 4), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
                    [e setComputePipelineState:P->pf_asm_f8];
                    [e setBuffer:P->pf_Sc offset:0 atIndex:0]; [e setBuffer:P->pf_P8 offset:0 atIndex:1]; [e setBuffer:P->pf_stt offset:0 atIndex:2];
                    [e setBytes:&a length:4 atIndex:3]; [e setBytes:&n length:4 atIndex:4];
                    [e setBytes:&p0_h length:4 atIndex:5]; [e setBytes:&TK length:4 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(row_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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

static void commitRank64(id<MTLCommandQueue> q, PipeT *P, Rank64 *R, uint32_t p0, const TreeGDNPrm *tp) {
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
    [cb waitUntilCompleted];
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

// Single-pass 32-wide NEON threshold-filtered exact top-K on one rank's half-vocab (124,160 fp16, ~10 us/row!).
// Sorted descending by value, ascending by global token ID on ties.
static void neonHalfTopK(const float16_t *row, uint32_t vbase, int V, int K, BestTok *out) {
    if (K > V) K = V;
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
    int V32 = V - 31;
    for (; i < V32; i += 32) {
        float16x8_t v0 = vld1q_f16(row + i);
        float16x8_t v1 = vld1q_f16(row + i + 8);
        float16x8_t v2 = vld1q_f16(row + i + 16);
        float16x8_t v3 = vld1q_f16(row + i + 24);
        uint16x8_t m = vorrq_u16(
            vorrq_u16(vcgeq_f16(v0, vth), vcgeq_f16(v1, vth)),
            vorrq_u16(vcgeq_f16(v2, vth), vcgeq_f16(v3, vth))
        );
        if (__builtin_expect(vmaxvq_u16(m) != 0, 0)) {
            for (int j = 0; j < 32; j++) {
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
        uint32_t n = 4000;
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
static inline void shmWaitExchange16(Tp2Shm *shm, uint64_t s) {
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (now_us() - t0 > 8e6) die("shmExchange16 timeout (8s) -- helper or peer died?");
    }
}
static inline void shmExchange16(Tp2Shm *shm, uint64_t *seq, uint32_t bytes) {
    shmWaitExchange16(shm, shmStartExchange16(shm, seq, bytes));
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
static inline uint64_t shmStartExchange256Buf(Tp2Shm *shm, uint64_t *seq, uint32_t buf_idx) {
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, HELPER_OP_RDMA_EXCH256, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, (uint32_t)SHM_PF256_BYTES | (buf_idx & 1u), memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    return s;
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
    f16x64_to_f32_S((const uint16_t *)(buf + TP2_GDN_CS_BYTES), (float *)L->S.contents, TP2_GDN_S_ELEMS);
}
static void extractGdnRank(LayerGPU *L, uint8_t *buf) {
    memcpy(buf, L->CS.contents, TP2_GDN_CS_BYTES);
    f32_S_to_f16x64((const float *)L->S.contents, (uint16_t *)(buf + TP2_GDN_CS_BYTES), TP2_GDN_S_ELEMS);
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

// ---- Core 64-Layer Verify Step (shared by Rank 0 and Rank 1; supports dynamic T=8 / T=16!) -------------------------
static void runVerify64(id<MTLCommandQueue> q, PipeT *P, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                        id<MTLBuffer> xbuf, id<MTLBuffer> mix_send, Tp2CtrlShm *ctrl,
                        const Tp2Req *req, Tp2Resp *resp, int T_run) {
    kaTouch();
    int T = T_run;
    R->last_T = T;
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

    // Pre-encode layer 0 mixer CB before loop; subsequent mixer & FFN CBs encode while RDMA is in flight!
    id<MTLCommandBuffer> cb_mix = nil;
    @autoreleasepool {
        cb_mix = [q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e0 = [cb_mix computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeHalfMixer(e0, P, &R->L[0], R->Lmax, xbuf, mix_send, req->p0, &tp, &ap);
        [e0 endEncoding];
    }

    for (int i = 0; i < R->n_layers; i++) {
        [cb_mix commit];
        [cb_mix waitUntilCompleted];
        if (g_prof) pf_gmix += cbGpuUs(cb_mix);
        cb_mix = nil;

        double tr0 = g_prof ? now_us() : 0.0;
        uint64_t s1 = use_exch16 ? shmStartExchange16(shm, seq, msgBytes) : shmStartExchange(shm, seq, msgBytes);

        // Hide GPU FFN Metal command buffer encoding completely behind RDMA #1!
        id<MTLCommandBuffer> cbf = nil;
        @autoreleasepool {
            cbf = [q commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encodeGpuFFNSlice(ef, P, &R->L[i], xbuf, P->ffn_y16);
            [ef endEncoding];
        }

        const _Float16 *r_ptr1;
        if (use_exch16) {
            shmWaitExchange16(shm, s1);
            r_ptr1 = (const _Float16 *)shm->recv16_buf;
        } else {
            uint32_t sl1 = shmWaitExchange(shm, s1);
            r_ptr1 = (const _Float16 *)shm->recv_buf[sl1];
        }
        double tc0 = g_prof ? now_us() : 0.0;
        if (g_prof) pf_rdma += (tc0 - tr0);
        add3AndPackANEInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr1,
                          (_Float16 *)CAI.buf_addr(ane_x_arr[i]), ane_xst_a[i], dec_inv_p, T);
        shmRelease(shm, s1);
        if (g_prof) pf_cpu += (now_us() - tc0);

        [cbf commit];
        double ta0 = g_prof ? now_us() : 0.0;
        if (CAI.run(1, &ane_bind_arr[i], NULL, err, sizeof err) != 0) die("ANE L%d: %s", i, err);
        if (g_prof) pf_ane += (now_us() - ta0);
        [cbf waitUntilCompleted];
        if (g_prof) pf_gffn += cbGpuUs(cbf);
        cbf = nil;

        double tc1 = g_prof ? now_us() : 0.0;
        sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(ane_y_arr[i]), ane_yst_a[i],
                        (const _Float16 *)P->ffn_y16.contents, (_Float16 *)shm->send_buf, T);
        double tr1 = g_prof ? now_us() : 0.0;
        if (g_prof) pf_cpu += (tr1 - tc1);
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

        const _Float16 *r_ptr2;
        if (use_exch16) {
            shmWaitExchange16(shm, s2);
            r_ptr2 = (const _Float16 *)shm->recv16_buf;
        } else {
            uint32_t sl2 = shmWaitExchange(shm, s2);
            r_ptr2 = (const _Float16 *)shm->recv_buf[sl2];
        }
        double tc2 = g_prof ? now_us() : 0.0;
        if (g_prof) pf_rdma += (tc2 - tr1);
        if (i + 1 < R->n_layers) {
            add3InPlaceInv((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2, dec_inv_p, T);
        } else {
            add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf, r_ptr2,
                           (_Float16 *)CAI.buf_addr(hx_buf), hx_st, T);
        }
        shmRelease(shm, s2);
        if (g_prof) pf_cpu += (now_us() - tc2);

        if (ctrl && next_tap < TP2_NTAPS && i == TAP_LAYERS[next_tap]) {
            captureTap((const uint16_t *)xbuf.contents, ctrl->taps, next_tap, T);
            next_tap++;
        }
    }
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

    if (CAI.run(1, &h_bind, NULL, err, sizeof err) != 0) die("ANE head: %s", err);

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
            shmExchange16(shm, seq, msgBytes);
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

// ---- NP8 x T_GPU=512 + Zero-Pack 1-IO Ffn8 Cross-Layer Pipelined TP2 Prefill (NP8=2..8 -> 513..4096 tok!) ---------
// 4096 = 1x4096 (NP8=8, D=4!), 3335 = 1x3335 (NP8=7, D=3!), 1.51x faster cold LUT4, zero-copy x512 & zero-copy emb!
static void runPrefill2048(id<MTLCommandQueue> q, PipeT *P512, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                           Pf256Bufs *B, Tp2CtrlShm *ctrl, const Tp2Req *req, Tp2Resp *resp) {
    kaTouch();
    uint32_t nv_tot = req->count;
    int NP8 = (int)((nv_tot + 511u) / 512u);
    if (NP8 < 2) NP8 = 2;
    if (NP8 > 8) NP8 = 8;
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
    int want_logits = ((req->flags & 1u) != 0);
    int want_taps   = ((req->flags & 2u) != 0) && (R->rank == 0) && (ctrl != NULL) && (nv_tot <= 4096u);
    const int TAP_LAYERS[TP2_NTAPS] = {5, 19, 33, 47, 61};
    int next_tap[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint16_t *taps_base = want_taps ? (uint16_t *)ctrl->xfer : NULL;
    int D = (g_pf_depth >= 1 && g_pf_depth < NP8) ? g_pf_depth : ((NP8 >= 8) ? 4 : ((NP8 >= 6) ? 3 : ((NP8 >= 4) ? 2 : 1)));

    const size_t HALF_CH = TP2_HID / 2;                              // 2560 ch
    const size_t HALF_ELEMS = HALF_CH * 512u;                        // 2560 * 512 f16 = 2.56 MB = SHM_PF256_BYTES!
    const size_t SL_CH = HALF_CH / 4u;                               // 640 ch per GCD slice
    const size_t SL_ELEMS = SL_CH * 512u;                            // 640 * 512 f16 = 640 KB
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
        if (want_taps && next_tap[(pp)] < TP2_NTAPS && (prev_li) == TAP_LAYERS[next_tap[(pp)]]) { \
            captureTapNV((const uint16_t *)_xp, taps_base + (size_t)((pp) * 512u) * TP2_NTAPS * TP2_HID, \
                         next_tap[(pp)], (int)nvP[(pp)], 512); \
            next_tap[(pp)]++; \
        } \
        if ((next_li) < R->n_layers) { QMIX512((next_li), (pp)); } \
    } while (0)

    int total_steps = R->n_layers * NP8;
    for (int p = 0; p < NP8; p++) { QMIX512(0, p); }
    for (int step = 0; step < total_steps; step++) {
        @autoreleasepool {
            int i = step / NP8, pp = step % NP8;
            DMIX512(i, pp);
            EOCT512(i, pp);
            if (step >= D) {
                int ps = step - D;
                int pi = ps / NP8, ppp = ps % NP8;
                COCT512(pi, ppp, pi + 1);
            }
        }
    }
    for (int ps = total_steps - D; ps < total_steps; ps++) {
        @autoreleasepool {
            int pi = ps / NP8, ppp = ps % NP8;
            COCT512(pi, ppp, R->n_layers);
        }
    }

    #undef QMIX512
    #undef DMIX512
    #undef EOCT512
    #undef COCT512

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
static void runRank1Loop(id<MTLCommandQueue> q, PipeT *P, PipeT *P8, PipeT *P64, PipeT *P128, PipeT *P256, PipeT *P512, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
                         id<MTLBuffer> xbuf, id<MTLBuffer> mix_send, id<MTLBuffer> xbuf64, id<MTLBuffer> mix_send64,
                         Pf128Bufs *pf128, Pf256Bufs *pf256) {
    printf("WORKER R1: ready (T=%d dyn_t8=%d emb_ids=%d pf64=%d pf128=%d pf256=%d pf384=%d pf768=%d pf1024=%d pf2048=%d pf4096=%d tgpu=%d topk_rdma=1 prof=%d), waiting for commands from R0 via helper...\n",
           R->T, R->has_dyn_t8, R->emb_fp16 != NULL, R->has_pf64, R->has_pf64, R->has_pf64, R->has_pf64_2, R->has_pf64_2, R->has_pf64_4, R->has_pf64_8, R->has_pf64_8,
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
            uint32_t pack = ack | (R->has_pf64 ? 0x100u : 0u) | 0x200u | 0x400u | 0x800u
                          | (R->has_pf64_2 ? 0x3000u : 0u) | (R->has_pf64_4 ? 0x4000u : 0u)
                          | (R->has_pf64_8 ? 0x8000u : 0u)
                          | (R->has_dyn_t8 ? 0x02u : 0u)
                          | (R->emb_fp16 ? 0x04u : 0u)
                          | (R->has_pf64_8 ? 0x08u : 0u)
                          | (has_dh ? 0x10u : 0u);
            shmSendBulk(shm, seq, &pack, sizeof pack);
        } else if (req.op == TP2_OP_RESET) {
            resetState64(R, (int)(req.flags & 1u));
            shmSendBulk(shm, seq, &ack, sizeof ack);
        } else if (req.op == TP2_OP_PUSH_GDN) {
            shmRecvBulk(shm, seq, shm->bulk_buf, TP2_GDN_RANK_BYTES, 0);
            if (req.layer < (uint32_t)R->n_layers && !R->L[req.layer].is_attn) {
                applyGdnRank(&R->L[req.layer], shm->bulk_buf);
            }
            shmSendBulk(shm, seq, &ack, sizeof ack);
        } else if (req.op == TP2_OP_PULL_GDN) {
            if (req.layer < (uint32_t)R->n_layers && !R->L[req.layer].is_attn) {
                extractGdnRank(&R->L[req.layer], shm->bulk_buf);
            }
            shmSendBulk(shm, seq, shm->bulk_buf, TP2_GDN_RANK_BYTES);
        } else if (req.op == TP2_OP_PUSH_KV) {
            uint32_t nb = (uint32_t)kvChunkBytes(req.count);
            shmRecvBulk(shm, seq, shm->bulk_buf, nb, 0);
            if (req.layer < (uint32_t)R->n_layers && R->L[req.layer].is_attn && req.p0 + req.count <= R->Lmax) {
                applyKvRank(&R->L[req.layer], R->Lmax, req.p0, req.count, shm->bulk_buf);
            }
            shmSendBulk(shm, seq, &ack, sizeof ack);
        } else if (req.op == TP2_OP_PULL_KV) {
            uint32_t nb = (uint32_t)kvChunkBytes(req.count);
            if (req.layer < (uint32_t)R->n_layers && R->L[req.layer].is_attn && req.p0 + req.count <= R->Lmax) {
                extractKvRank(&R->L[req.layer], R->Lmax, req.p0, req.count, shm->bulk_buf);
            }
            shmSendBulk(shm, seq, shm->bulk_buf, nb);
        } else if (req.op == TP2_OP_VERIFY) {
            int T_run = (int)req.count;
            PipeT *P_use = (T_run == 8 && P8) ? P8 : P;
            uint32_t emb_b = (uint32_t)(TP2_HID * T_run * 2);
            shmRecvBulk(shm, seq, xbuf.contents, emb_b, 0);
            runVerify64(q, P_use, R, shm, seq, xbuf, mix_send, NULL, &req, NULL, T_run);
        } else if (req.op == TP2_OP_COMMIT) {
            kaTouch();
            int T_cm = (R->last_T > 0) ? R->last_T : R->T;
            PipeT *P_cm = (T_cm == 8 && P8) ? P8 : P;
            TreeGDNPrm tp; AttnPrm ap;
            int32_t dummy_p[16] = {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
            buildTreePrm(&tp, &ap, dummy_p, req.commit_path, (int)req.count, T_cm);
            @autoreleasepool { commitRank64(q, P_cm, R, req.p0, &tp); }
            shmSendBulk(shm, seq, &ack, sizeof ack);
        } else if (req.op == TP2_OP_PREFILL64) {
            shmRecvBulk(shm, seq, xbuf64.contents, (uint32_t)SHM_PF_BYTES, 0);
            runPrefill64(q, P64, R, shm, seq, xbuf64, mix_send64, NULL, &req, NULL);
        } else if (req.op == TP2_OP_PREFILL128) {
            shmRecvBulk(shm, seq, shm->bulk_buf, (uint32_t)(2 * SHM_PF_BYTES), 0);
            memcpy(pf128->xA.contents, shm->bulk_buf, SHM_PF_BYTES);
            memcpy(pf128->xB.contents, shm->bulk_buf + SHM_PF_BYTES, SHM_PF_BYTES);
            runPrefill128(q, P64, R, shm, seq, pf128, NULL, &req, NULL);
        } else if (req.op == TP2_OP_PREFILL256) {
            shmRecvBulk(shm, seq, shm->bulk_buf, (uint32_t)(4 * SHM_PF_BYTES), 0);
            for (int s = 0; s < 4; s++) memcpy(pf256->x[s].contents, shm->bulk_buf + (size_t)s * SHM_PF_BYTES, SHM_PF_BYTES);
            runPrefill256(q, P64, R, shm, seq, pf256, NULL, &req, NULL);
        } else if (req.op == TP2_OP_PREFILL384) {
            shmRecvBulk(shm, seq, shm->bulk_buf, (uint32_t)(6 * SHM_PF_BYTES), 0);
            for (int s = 0; s < 6; s++) memcpy(pf256->x[s].contents, shm->bulk_buf + (size_t)s * SHM_PF_BYTES, SHM_PF_BYTES);
            runPrefill384(q, P64, P128, R, shm, seq, pf256, NULL, &req, NULL);
        } else if (req.op == TP2_OP_PREFILL768) {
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
            int np8 = (int)((req.count + 511u) / 512u);
            if (np8 < 2) np8 = 2;
            if (np8 > 8) np8 = 8;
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
            runPrefill2048(q, P512, R, shm, seq, pf256, NULL, &req, NULL);
        } else if (req.op == TP2_OP_DRAFT_HEAD) {
            runDraftHead8(R, shm, seq, NULL, &req, NULL);
        } else {
            fprintf(stderr, "WORKER R1: unknown op %u\n", req.op);
            break;
        }
    }
    printf("WORKER R1: exiting cleanly.\n"); fflush(stdout);
}

// ---- Rank 0 Daemon Loop (Unix Socket + Control SHM) ----------------------------------------------------------------
static void runRank0Loop(id<MTLCommandQueue> q, PipeT *P, PipeT *P8, PipeT *P64, PipeT *P128, PipeT *P256, PipeT *P512, Rank64 *R, Tp2Shm *shm, uint64_t *seq,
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
                int r0_draft_head = (R->has_dyn_t8 && R->head_bind8 != NULL) || (R->T == 8 && R->head_bind != NULL);
                resp.status = ((ack & 0xFFFF0001u) == 0xA5A50001u) ? 0 : -1;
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
                if (r1_topk) caps |= TP2_CAP_TOPK_RDMA;
                resp.reserved = caps;
            } else if (req.op == TP2_OP_RESET) {
                shmSendBulk(shm, seq, &req, sizeof req);
                resetState64(R, (int)(req.flags & 1u));
                shmRecvBulk(shm, seq, &ack, sizeof ack, 0);
                resp.status = 0;
            } else if (req.op == TP2_OP_PUSH_GDN) {
                if (req.layer >= (uint32_t)R->n_layers || R->L[req.layer].is_attn) {
                    resp.status = -2;
                } else {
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
                    uint32_t emb_b = (uint32_t)(TP2_HID * T_run * 2);
                    shmSendBulk(shm, seq, &req, sizeof req);
                    shmSendBulk(shm, seq, ctrl->emb, emb_b);
                    memcpy(xbuf.contents, ctrl->emb, emb_b);
                    runVerify64(q, P_use, R, shm, seq, xbuf, mix_send, ctrl, &req, &resp, T_run);
                }
            } else if (req.op == TP2_OP_COMMIT) {
                int T_cm = (R->last_T > 0) ? R->last_T : R->T;
                if (req.count == 0 || (int)req.count > T_cm || req.p0 + (uint32_t)T_cm > R->Lmax) {
                    resp.status = -5;
                } else {
                    kaTouch();
                    double tc0 = now_us();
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
                if (!R->has_pf64_8 || !P512 || !pf256 || req.count <= 512u || req.count > 8u * 512u ||
                    req.p0 + (uint32_t)(np8 * 512) > R->Lmax || (by_ids && !R->emb_fp16)) {
                    resp.status = -12;
                } else {
                    shmSendBulk(shm, seq, &req, sizeof req);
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

    int rank = -1, T = 8, n_layers = TP2_NLAYERS, allow_pf64 = 1;
    uint32_t Lmax = 98304;
    const char *metalPath = NULL, *modelDir = NULL, *shmName = NULL;
    const char *sockPath = "/tmp/tp2_worker_r0.sock";
    const char *ctrlShmName = "/tp2_ctrl_r0";
    const char *benchPfCsv = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rank") && i + 1 < argc) rank = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--metal") && i + 1 < argc) metalPath = argv[++i];
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) modelDir = argv[++i];
        else if (!strcmp(argv[i], "--shm") && i + 1 < argc) shmName = argv[++i];
        else if (!strcmp(argv[i], "--T") && i + 1 < argc) T = atoi(argv[++i]);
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
    if (n_layers <= 0 || n_layers > TP2_NLAYERS || (n_layers % 8) != 0) die("--layers must be 8,16,...,64");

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
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError *merr = nil;
    NSString *metalSrc = [NSString stringWithContentsOfFile:@(metalPath) encoding:NSUTF8StringEncoding error:&merr];
    if (!metalSrc) die("read metal %s: %s", metalPath, merr.localizedDescription.UTF8String);

    printMem("worker_before_load");
    PipeT P; initPipeT(dev, metalSrc, T, &P);
    Rank64 *R = calloc(1, sizeof(Rank64));
    loadRank64(dev, @(modelDir), rank, T, n_layers, Lmax, allow_pf64, P.dummy, R);
    if (R->T != T) {
        T = R->T;
        initPipeT(dev, metalSrc, T, &P);
    }

    const char *prof_env = getenv("TP2_PROFILE");
    if (prof_env) g_prof = atoi(prof_env);
    const char *f8_env = getenv("TP2_FP8_ATTN");
    if (f8_env) g_fp8_attn = (atoi(f8_env) != 0);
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

    PipeT P8, P64, P128, P256, P512;
    PipeT *P8p = NULL, *P64p = NULL, *P128p = NULL, *P256p = NULL, *P512p = NULL;
    if (R->has_dyn_t8) {
        initPipeT(dev, metalSrc, 8, &P8);
        P8p = &P8;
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
    printMem("worker_after_load");

    id<MTLBuffer> mix_send = [dev newBufferWithBytesNoCopy:shm->send_buf length:SHM_SLOT_BYTES
                                                   options:MTLResourceStorageModeShared deallocator:nil];
    if (!mix_send) die("newBufferWithBytesNoCopy on shm->send_buf failed");
    id<MTLBuffer> xbuf = allocBuf(dev, (size_t)TP2_HID * T * 2);

    id<MTLCommandQueue> kaQ = [dev newCommandQueue];
    KAArgs ka = {kaQ, P.ka_spin, P.ka_buf};
    atomic_store(&g_ka_stop, 0);
    atomic_store(&g_ka_until_us, 0);
    pthread_t kat; pthread_create(&kat, NULL, kaThread, &ka);

    if (benchPfCsv) runBenchPF256(q, P64p, P128p, R, shm, &seq, pf256p, benchPfCsv);
    else if (rank == 0) runRank0Loop(q, &P, P8p, P64p, P128p, P256p, P512p, R, shm, &seq, xbuf, mix_send, xbuf64, mix_send64, pf128p, pf256p, sockPath, ctrlShmName);
    else runRank1Loop(q, &P, P8p, P64p, P128p, P256p, P512p, R, shm, &seq, xbuf, mix_send, xbuf64, mix_send64, pf128p, pf256p);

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
