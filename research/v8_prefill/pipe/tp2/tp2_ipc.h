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
#define SHM_T32_BYTES    327680                // 320 KB (20 x 16 KB pages; exact T=32 hidden exchange for B=4!)
#define SHM_T32_Q8_BYTES 174080                // 170 KB (160x32 fp16 scales + 5120x32 int8; 47% smaller RDMA!)
#define SHM_T32_Q6_BYTES 133120                // 130 KB (160x32 fp16 scales + 4+2 split int6; 59% smaller RDMA!)
#define SHM_T32_Q4_BYTES  92160                //  90 KB (160x32 fp16 scales + 4-bit int4; 72% smaller RDMA!)
#define SHM_PF_BYTES     655360                // 640 KB (40 x 16 KB pages; exact T=64 hidden exchange)
#define SHM_PF256_BYTES  (4 * SHM_PF_BYTES)    // 2.56 MB (exact T=256 quad hidden exchange, 4x640KB pipelined!)
#define SHM_BULK_BYTES   (4 * 1024 * 1024)     // 4 MiB reliable TCP bulk staging buffer
#define CTRL_XFER_BYTES  (208 * 1024 * 1024)   // 208 MiB host <-> rank0 control SHM transfer buffer (holds up to 4096 taps = 209.7 MB!)

// Helper shm->cmd_op values
#define HELPER_OP_RDMA_EXCH      1u
#define HELPER_OP_BARRIER        2u
#define HELPER_OP_QUIT           3u
#define HELPER_OP_TCP_SEND       4u
#define HELPER_OP_TCP_RECV       5u  // active recv (fails fast on peer-dead timeout)
#define HELPER_OP_RDMA_EXCH64    6u
#define HELPER_OP_TCP_RECV_IDLE  7u  // idle wait for next RPC command on Rank 1 (loops on EAGAIN)
#define HELPER_OP_RDMA_EXCH256   8u  // pipelined 2.56 MB (4x640 KB back-to-back) RDMA exchange for PF1024/PF2048/PF4096
#define HELPER_OP_RDMA_EXCH16    9u  // pipelined 160 KB (2x80 KB back-to-back on qp) for dynamic T=16 verify alongside T=8!
#define HELPER_OP_RDMA_EXCH32   10u  // single-WR 320 KB (T=32) RDMA exchange on qp32 for B=4 verify & B=4 drafter!
#define HELPER_OP_RDMA_EXCH32_Q8 11u // single-WR 170 KB (T=32 block-32 INT8) RDMA exchange on qp32q!

typedef struct {
    _Atomic uint64_t cmd_seq;       // compute increments after filling send_buf / bulk_buf / pf_send_buf
    uint8_t pad0[56];
    _Atomic uint64_t ack_seq;       // helper sets = cmd_seq after op completes
    uint8_t pad1[56];
    _Atomic uint64_t rel_seq;       // compute sets = cmd_seq after reading recv_buf/pf_recv_buf/pf256_recv_buf (op=1,6,8)
    uint8_t pad2[56];
    _Atomic uint32_t cmd_op;
    _Atomic uint32_t cmd_bytes;
    _Atomic uint32_t recv_slot;
    _Atomic uint32_t ready;         // helper sets 1 when QP/TCP is ready
    uint8_t pad3[16384 - 208];      // align send_buf to 16 KB page boundary for Metal newBufferWithBytesNoCopy
    uint8_t send_buf[SHM_SLOT_BYTES];
    uint8_t recv_buf[RDMA_RING][SHM_SLOT_BYTES];
    uint8_t bulk_buf[SHM_BULK_BYTES];
    uint8_t pf_send_buf[SHM_PF256_BYTES];          // first 640 KB used by EXCH64, full 2.56 MB used by EXCH256 (1 single MR!)
    uint8_t pf_recv_buf[RDMA_RING][SHM_PF_BYTES];
    uint8_t t32_recv_buf[RDMA_RING][SHM_T32_BYTES]; // dedicated 320 KB (T=32 FP16 or 170 KB INT8) zero-copy RDMA RX ring!
    uint8_t pf256_recv_buf[SHM_PF256_BYTES];       // host-only SHM staging buf 0 (0 pinned RDMA MR bytes!)
    uint8_t pf256_recv_buf2[SHM_PF256_BYTES];      // host-only SHM staging buf 1 for overlapped _hf=0/_hf=1 EXCH256!
    uint8_t recv16_buf[SHM_SLOT_BYTES];            // host-only SHM staging for dynamic T=16 EXCH16 (2x80 KB, 0 MR bytes!)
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
#define TP2_OP_PREFILL384 13u       // 6-stream (3x Ffn2 pair) pipelined 6xT=64 TP2 prefill (p0, count=nv 321..384, 0 bubbles!)
#define TP2_OP_PREFILL768  14u      // NPx T_GPU=128 cross-layer pipelined TP2 prefill (NP=2..6, 129..768 tok)
#define TP2_OP_PREFILL1024 15u      // NP4x T_GPU=256 + Ffn4 cross-layer pipelined TP2 prefill (NP4=2..4, 257..1024 tok)
#define TP2_OP_PREFILL2048 16u      // NP8x T_GPU=512 + Ffn8_1io cross-layer pipelined TP2 prefill (NP8=2..8, 513..4096 tok)
#define TP2_OP_DRAFT_HEAD  17u      // Distributed 2-ANE shared draft head (head_T8 on R0+R1) + RDMA merged top-K!
#define TP2_OP_DRAFT_SYNC    18u      // Sync Python drafter KV ring (slot_pos + 5L K/V) to TP2 GPU drafter on prefill/restore
#define TP2_OP_DRAFT_STEP    19u      // Full 5-layer TP2 Metal 4 GPU DFlash2 drafter + direct 2-ANE head_T8 + optional fused commit!
#define TP2_OP_SET_SLOT      20u      // Multi-slot continuous batching: switch active resident slot (layer=slot_id, count=need_ctx, p0=keep_rows)
#define TP2_OP_CLONE_SLOT    21u      // Local GPU clone of KV[0..count) + GDN + drafter ring (layer=src, flags=dst|0x100*use_sys, p0=need_ctx)
#define TP2_OP_FREE_SLOT     22u      // Evict idle slot KV buffers (layer=slot_id) to reclaim GPU memory
#define TP2_OP_SAVE_SYS      23u      // Save local 48L GDN + 5L drafter 'system' snapshot (layer=slot_id, count=pos)
#define TP2_OP_VERIFY_BATCH2 24u      // True batched B=2 x T=8 (=T=16) verify across two resident slots (layer=slotA|(slotB<<8), p0=p0A, count=p0B)
#define TP2_OP_COMMIT_BATCH2 25u      // Commit both slotA and slotB in one RPC (layer=slotA|(slotB<<8), p0=p0A, count=p0B, flags=lenA|(lenB<<8))
#define TP2_OP_VERIFY_BATCH4 26u      // True batched B=2..4 x T=8 (=T=32) verify in ONE 64L pass (hdr in ctrl->xfer, argmax+topk in ctrl->xfer)
#define TP2_OP_DRAFT_BATCH   27u      // Batched B=2 (T=16) or B=3..4 (T=32) 5L GPU drafter + fused COMMIT_BATCH + packed head_T16!

#define TP2_MAX_SLOTS 4u
#define TP2_CLONE_USE_SYS    0x100u
#define TP2_SLOT_ALLOW_SHRINK 0x1u

// Feature capability bits returned in TP2_OP_PING resp.reserved:
#define TP2_CAP_PF64       (1u << 0)
#define TP2_CAP_PF128      (1u << 1)
#define TP2_CAP_TOPK_RDMA  (1u << 2)
#define TP2_CAP_PF256      (1u << 3)
#define TP2_CAP_PF384      (1u << 4)
#define TP2_CAP_PF768      (1u << 5)
#define TP2_CAP_PF1024     (1u << 6)
#define TP2_CAP_PF2048     (1u << 7)
#define TP2_CAP_DYN_T8     (1u << 8)
#define TP2_CAP_EMB_IDS    (1u << 9)
#define TP2_CAP_PF4096     (1u << 10)
#define TP2_CAP_DRAFT_HEAD (1u << 11)
#define TP2_CAP_GPU_DRAFT  (1u << 12)
#define TP2_CAP_MULTI_SLOT (1u << 13)
#define TP2_CAP_BATCH2     (1u << 14)
#define TP2_CAP_BATCH4     (1u << 15)
#define TP2_CAP_DRAFT_BATCH (1u << 16)

// TP2_OP_DRAFT_STEP flags:
#define TP2_DFLAG_COMMIT      (1u << 0)  // Fuse commitRank64 + ingest accepted last_taps[commit_path] before drafting!
#define TP2_DFLAG_XFER_TAPS   (1u << 1)  // Ingest count raw taps [count, 25600] fp16 from ctrl->xfer instead of last_taps
#define TP2_DFLAG_INGEST_ONLY (1u << 2)  // Only run optional commit + fc + 5L ctx_kv ingest (skip 5L draft body + head)
#define TP2_DFLAG_TOPK_SHIFT  8u
#define TP2_DFLAG_TOPK_MASK   0xFFu

// Prefill flags:
#define TP2_PFLAG_IDS      (1u << 3)  // ctrl->xfer holds int32_t token IDs[nv_tot] instead of fp16 embeddings!

// TP2_OP_VERIFY flags:
//   bit 0: want full [T, VOCAB] fp16 logits in ctrl->logits (fallback when top_k==0 or top_k>1024)
//   bit 1: want distributed NEON top-K via RDMA (K = (flags >> 16) & 0xFFF, 1..1024; zero TCP!)
//          Result written to ctrl->xfer: uint32_t ids[T*K] followed by float vals[T*K].
#define TP2_VFLAG_LOGITS     (1u << 0)
#define TP2_VFLAG_TOPK_RDMA  (1u << 1)
#define TP2_VFLAG_EMB_IDS    (1u << 2) // req.commit_path[0..T-1] holds token IDs -> skip 80/160 KB TCP emb send!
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

typedef struct {
    uint32_t token_ids[32];    // 4 slots x 8 token IDs
    int32_t  parent[32];       // 4 slots x 8 parents
    int32_t  depth[32];        // 4 slots x 8 depths
    uint32_t p0[4];            // 4 slot positions
    uint32_t slot_ids[4];      // 4 resident slot IDs
} Tp2Batch4VerifyHdr;

typedef struct {
    uint32_t slot_ids[4];      // 4 resident slot IDs
    uint32_t p0[4];            // draft start position per slot
    uint32_t commit_p0[4];     // previous verify p0 per slot (for commit + ctx taps)
    uint32_t n_rows[4];        // accepted rows per slot (0..8)
    int32_t  anc_id[4];        // anchor token ID per slot
    uint32_t commit_path[4][8];// accepted row indices (0..7) per slot
} Tp2BatchDraftHdr;

// Control POSIX SHM shared between Python v8_server.py and local tp2_worker (Rank 0).
// Exact byte offsets (all 64-byte aligned, no padding ambiguity in Python ctypes/mmap):
//   emb:    [TP2_HID, TP2_MAX_T] fp16 -> 163,840 B (offset 0)
//   taps:   [TP2_MAX_T, TP2_NTAPS, TP2_HID] fp16 -> 819,200 B (offset 163,840)
//   logits: [TP2_MAX_T, TP2_VOCAB] fp16 -> 7,946,240 B (offset 983,040)
//   xfer:   58,720,256 B (offset 8,929,280)
typedef struct {
    uint16_t emb[TP2_HID * TP2_MAX_T];
    uint16_t taps[TP2_MAX_T * TP2_NTAPS * TP2_HID];
    uint16_t logits[TP2_MAX_T * TP2_VOCAB];
    uint8_t  xfer[CTRL_XFER_BYTES];
} Tp2CtrlShm;

#endif // TP2_IPC_H
