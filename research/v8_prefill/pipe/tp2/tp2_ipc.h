// Shared IPC definitions for Arch 3A TP2 (tp2_rdma_helper <-> tp2_worker <-> Python tp2_verify).
#ifndef TP2_IPC_H
#define TP2_IPC_H

#include <stdatomic.h>
#include <stdint.h>

#define TP2_NLAYERS      64
#define TP2_NCHUNKS      8
#define TP2_HID          5120
#define TP2_VOCAB        248320
#define TP2_V_HALF       124160
#define TP2_NTAPS        5
#define TP2_MAX_T        16
#define TP2_PF_T         64

#define RDMA_RING        4
#define RDMA_SEND_ID     0xffffffffULL
#define SHM_SLOT_BYTES   262144                // 256 KB (16 KB aligned; holds up to T=16 160 KB)
#define SHM_PF_BYTES     655360                // 640 KB (40 x 16 KB pages; exact T=64 hidden exchange)
#define SHM_BULK_BYTES   (4 * 1024 * 1024)     // 4 MiB reliable TCP bulk staging buffer
#define CTRL_XFER_BYTES  (8 * 1024 * 1024)     // 8 MiB host <-> rank0 control SHM transfer buffer

// Helper shm->cmd_op values
#define HELPER_OP_RDMA_EXCH      1u
#define HELPER_OP_BARRIER        2u
#define HELPER_OP_QUIT           3u
#define HELPER_OP_TCP_SEND       4u
#define HELPER_OP_TCP_RECV       5u  // active recv (fails fast on peer-dead timeout)
#define HELPER_OP_RDMA_EXCH64    6u
#define HELPER_OP_TCP_RECV_IDLE  7u  // idle wait for next RPC command on Rank 1 (loops on EAGAIN)

typedef struct {
    _Atomic uint64_t cmd_seq;       // compute increments after filling send_buf / bulk_buf / pf_send_buf
    uint8_t pad0[56];
    _Atomic uint64_t ack_seq;       // helper sets = cmd_seq after op completes
    uint8_t pad1[56];
    _Atomic uint64_t rel_seq;       // compute sets = cmd_seq after reading recv_buf/pf_recv_buf (op=1,6)
    uint8_t pad2[56];
    _Atomic uint32_t cmd_op;
    _Atomic uint32_t cmd_bytes;
    _Atomic uint32_t recv_slot;
    _Atomic uint32_t ready;         // helper sets 1 when QP/TCP is ready
    uint8_t pad3[16384 - 208];      // align send_buf to 16 KB page boundary for Metal newBufferWithBytesNoCopy
    uint8_t send_buf[SHM_SLOT_BYTES];
    uint8_t recv_buf[RDMA_RING][SHM_SLOT_BYTES];
    uint8_t bulk_buf[SHM_BULK_BYTES];
    uint8_t pf_send_buf[SHM_PF_BYTES];
    uint8_t pf_recv_buf[RDMA_RING][SHM_PF_BYTES];
} Tp2Shm;

// Worker RPC opcodes (Python <-> Rank 0 Unix socket, and Rank 0 <-> Rank 1 via helper bulk TCP)
#define TP2_OP_PING       1u
#define TP2_OP_RESET      2u
#define TP2_OP_PUSH_GDN   3u
#define TP2_OP_PULL_GDN   4u
#define TP2_OP_PUSH_KV    5u
#define TP2_OP_PULL_KV    6u
#define TP2_OP_VERIFY     7u
#define TP2_OP_COMMIT     8u
#define TP2_OP_QUIT       9u
#define TP2_OP_PREFILL64  10u       // Option B: T=64 TP2 prefill block (p0, count=nv 1..64, flags: bit0=logits, bit1=taps)
#define TP2_OP_PREFILL128 11u       // 2-stream pipelined 2xT=64 TP2 prefill (p0, count=nv 65..128, supports taps)
#define TP2_OP_PREFILL256 12u       // 4-stream pipelined 4xT=64 TP2 prefill (p0, count=nv 193..256, max GPU||ANE||RDMA overlap)

// Feature capability bits returned in TP2_OP_PING resp.reserved:
#define TP2_CAP_PF64       (1u << 0)
#define TP2_CAP_PF128      (1u << 1)
#define TP2_CAP_TOPK_RDMA  (1u << 2)
#define TP2_CAP_PF256      (1u << 3)

// TP2_OP_VERIFY flags:
//   bit 0: want full [T, VOCAB] fp16 logits in ctrl->logits (fallback when top_k==0 or top_k>1024)
//   bit 1: want distributed NEON top-K via RDMA (K = (flags >> 16) & 0xFFF, 1..1024; zero TCP!)
//          Result written to ctrl->xfer: uint32_t ids[T*K] followed by float vals[T*K].
#define TP2_VFLAG_LOGITS     (1u << 0)
#define TP2_VFLAG_TOPK_RDMA  (1u << 1)
#define TP2_VFLAG_TOPK_SHIFT 16u
#define TP2_VFLAG_TOPK_MASK  0xFFFu

// Maximum KV rows per single PUSH_KV / PULL_KV call (3840 * 1032 B = 3.96 MB <= SHM_BULK_BYTES)
#define TP2_KV_MAX_CHUNK 3840u

// Per-layer GDN transfer payload for ONE rank:
//   CS[3 * 5120] fp32 (61,440 B) + S_x64[24 * 128 * 128] fp16 (786,432 B) = 847,872 B
#define TP2_GDN_CS_BYTES (3u * 5120u * 4u)
#define TP2_GDN_S_ELEMS  (24u * 128u * 128u)
#define TP2_GDN_S_BYTES  (TP2_GDN_S_ELEMS * 2u)
#define TP2_GDN_RANK_BYTES (TP2_GDN_CS_BYTES + TP2_GDN_S_BYTES)

typedef struct {
    uint32_t op;
    uint32_t layer;
    uint32_t p0;
    uint32_t count;          // nrows (KV), T (VERIFY), commit_len (COMMIT)
    uint32_t flags;          // bit0: want_logits (VERIFY), scrub_kv (RESET)
    int32_t  parent[TP2_MAX_T];
    int32_t  depth[TP2_MAX_T];
    uint32_t commit_path[TP2_MAX_T];
} Tp2Req;

typedef struct {
    int32_t  status;         // 0 = OK, <0 = error
    uint32_t T;
    uint32_t Lmax;
    uint32_t reserved;
    uint32_t argmax[TP2_MAX_T];
    float    maxval[TP2_MAX_T];
    float    ms_layers;
    float    ms_head;
    float    ms_total;
    float    ms_commit;
} Tp2Resp;

// Control POSIX SHM shared between Python v8_server.py and local tp2_worker (Rank 0).
// Exact byte offsets (all 64-byte aligned, no padding ambiguity in Python ctypes/mmap):
//   emb:    [TP2_HID, TP2_MAX_T] fp16 -> 163,840 B (offset 0)
//   taps:   [TP2_MAX_T, TP2_NTAPS, TP2_HID] fp16 -> 819,200 B (offset 163,840)
//   logits: [TP2_MAX_T, TP2_VOCAB] fp16 -> 7,946,240 B (offset 983,040)
//   xfer:   8,388,608 B (offset 8,929,280)
typedef struct {
    uint16_t emb[TP2_HID * TP2_MAX_T];
    uint16_t taps[TP2_MAX_T * TP2_NTAPS * TP2_HID];
    uint16_t logits[TP2_MAX_T * TP2_VOCAB];
    uint8_t  xfer[CTRL_XFER_BYTES];
} Tp2CtrlShm;

#endif // TP2_IPC_H
