"""Arch 3A TP2 decode verifier client & v8_server.py integration shim (branch RDMA-tp2).

Connects v8_server.py (m6) to the local tp2_worker Rank 0 daemon over a localhost Unix domain socket
+ zero-copy POSIX shared memory (/tp2_ctrl_r0). Keeps zero Thunderbolt sockets inside Python or the
compute worker (all TB4 IB Verbs RDMA + reliable TCP bulk transfers stay inside tp2_rdma_helper).

Features:
  - Supports both T=8 (tree8 / chain) and T=16 (tree16, 2x tree width) natively.
  - Supports greedy (64 B RDMA argmax fast path) AND sampled (temp > 0, full 248,320-vocab fp16
    logits gather, 100% unmodified eng.dist / walk_sampled / top_p / top_k / min_p / presence / dry).
  - Supports DFlash2 drafter tap capture at layers [5, 19, 33, 47, 61] directly inside Rank 0 verify.
  - Supports prompt-lookup cycles (eng.ngram), multi-turn continuation prefill, decode snapshots,
    sysk restores, and forced </think> via lazy bidirectional state handover (PUSH_STATE / PULL_STATE).
  - Handles mb.pending > 0 cleanly by folding the bridge's lazy DeltaNet pending tape into (CS, S).

Env:
  TP2_VERIFY=1              Enable TP2 decode verify in v8_server.py
  TP2_SOCK                  Unix socket path (default /tmp/tp2_worker_r0.sock)
  TP2_CTRL_SHM              Control POSIX SHM name (default /tp2_ctrl_r0)
  TP2_TREE=1                Enable dynamic DFlash2 tree verify (default 1; 0 = chain only)
  TP2_TOPC=4                Top children per node in build_tree (default 4)
  TP2_TAU=1.5               Tree path probability temperature (default 1.5)
  TP2_SAMPLED=1             Use TP2 for sampled requests too (default 1)
"""
from __future__ import annotations

import ctypes
import mmap
import os
import socket
import struct
import time

import numpy as np

# Exact match with tp2_ipc.h (_Static_assert checked in tp2_worker.m)
TP2_NLAYERS = 64
TP2_HID = 5120
TP2_VOCAB = 248320
TP2_NTAPS = 5
TP2_MAX_T = 16
TP2_PF_T = 64
TP2_KV_MAX_CHUNK = 3840

TP2_OP_PING = 1
TP2_OP_RESET = 2
TP2_OP_PUSH_GDN = 3
TP2_OP_PULL_GDN = 4
TP2_OP_PUSH_KV = 5
TP2_OP_PULL_KV = 6
TP2_OP_VERIFY = 7
TP2_OP_COMMIT = 8
TP2_OP_QUIT = 9
TP2_OP_PREFILL64 = 10
TP2_OP_PREFILL128 = 11
TP2_OP_PREFILL256 = 12
TP2_OP_PREFILL384 = 13
TP2_OP_PREFILL768 = 14
TP2_OP_PREFILL1024 = 15
TP2_OP_PREFILL2048 = 16
TP2_OP_DRAFT_HEAD = 17
TP2_OP_DRAFT_SYNC = 18
TP2_OP_DRAFT_STEP = 19
TP2_OP_SET_SLOT = 20
TP2_OP_CLONE_SLOT = 21
TP2_OP_FREE_SLOT = 22
TP2_OP_SAVE_SYS = 23
TP2_OP_VERIFY_BATCH2 = 24
TP2_OP_COMMIT_BATCH2 = 25
TP2_OP_VERIFY_BATCH4 = 26
TP2_OP_DRAFT_BATCH = 27

TP2_CLONE_USE_SYS = 0x100
TP2_SLOT_ALLOW_SHRINK = 0x1

TP2_CAP_PF64 = 1 << 0
TP2_CAP_PF128 = 1 << 1
TP2_CAP_TOPK_RDMA = 1 << 2
TP2_CAP_PF256 = 1 << 3
TP2_CAP_PF384 = 1 << 4
TP2_CAP_PF768 = 1 << 5
TP2_CAP_PF1024 = 1 << 6
TP2_CAP_PF2048 = 1 << 7
TP2_CAP_DYN_T8 = 1 << 8
TP2_CAP_EMB_IDS = 1 << 9
TP2_CAP_PF4096 = 1 << 10
TP2_CAP_DRAFT_HEAD = 1 << 11
TP2_CAP_GPU_DRAFT = 1 << 12
TP2_CAP_MULTI_SLOT = 1 << 13
TP2_CAP_BATCH2 = 1 << 14
TP2_CAP_BATCH4 = 1 << 15
TP2_CAP_DRAFT_BATCH = 1 << 16
TP2_DFLAG_COMMIT = 1 << 0
TP2_DFLAG_XFER_TAPS = 1 << 1
TP2_DFLAG_INGEST_ONLY = 1 << 2
TP2_DFLAG_TOPK_SHIFT = 8
TP2_PFLAG_IDS = 1 << 3

TP2_VFLAG_LOGITS = 1 << 0
TP2_VFLAG_TOPK_RDMA = 1 << 1
TP2_VFLAG_EMB_IDS = 1 << 2
TP2_VFLAG_TOPK_SHIFT = 16

TP2_GDN_CS_BYTES = 3 * 5120 * 4
TP2_GDN_S_ELEMS = 24 * 128 * 128
TP2_GDN_S_BYTES = TP2_GDN_S_ELEMS * 2
TP2_GDN_RANK_BYTES = TP2_GDN_CS_BYTES + TP2_GDN_S_BYTES  # 847,872 B

CTRL_EMB_OFF = 0
CTRL_TAPS_OFF = 163840
CTRL_LOGITS_OFF = 983040
CTRL_XFER_OFF = 8929280
CTRL_XFER_BYTES = 208 * 1024 * 1024
CTRL_SHM_SIZE = CTRL_XFER_OFF + CTRL_XFER_BYTES

_REQ_STRUCT = struct.Struct("<5I16i16i16I")
_RESP_STRUCT = struct.Struct("<i3I16I16f4f")
assert _REQ_STRUCT.size == 212 and _RESP_STRUCT.size == 160

_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
_LIBC.shm_open.restype = ctypes.c_int


def _open_posix_shm_rw(name: str, size: int) -> mmap.mmap:
    """Open existing POSIX SHM without Python resource_tracker auto-unlink."""
    bname = name.encode("utf-8") if name.startswith("/") else ("/" + name).encode("utf-8")
    fd = _LIBC.shm_open(bname, os.O_RDWR, 0)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"shm_open({name!r}) failed: {os.strerror(err)}")
    try:
        return mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
    finally:
        os.close(fd)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(mv[got:], n - got)
        if k <= 0:
            raise ConnectionError(f"tp2_worker socket closed ({got}/{n} B)")
        got += k
    return bytes(buf)


def commit_pending_gdn_np(rec: np.ndarray, pend: np.ndarray, conv: np.ndarray, pending: int) -> tuple[np.ndarray, np.ndarray]:
    """Fold CoreAIQwenBridge lazy DeltaNet pending tape into committed (cs3 [3, 10240] f32, S_x64 [48, 128_v, 128_k] f16).

    Matches qwen38_coreai_build.py commit_pending (GDN_SV = 64.0) and kernels.metal gdn_state_in.
    """
    if pending <= 0:
        cs3 = np.ascontiguousarray(conv[:3], dtype=np.float32)
        s_x64 = np.ascontiguousarray(np.transpose(rec, (0, 2, 1)), dtype=np.float16)
        return cs3, s_x64
    k = int(pending)
    P = 8
    cs3 = np.ascontiguousarray(conv[k : k + 3], dtype=np.float32)
    r32 = np.asarray(rec, dtype=np.float32)                       # (48, 128_k, 128_v) scaled x64
    kp = np.asarray(pend[:, 0:k, :], dtype=np.float32)            # (48, k, 128_k)
    up = np.asarray(pend[:, P : P + k, :], dtype=np.float32)      # (48, k, 128_v) scaled x64
    wkp = np.asarray(pend[:, 2 * P : 2 * P + k, :], dtype=np.float32)  # (48, k, 128_k)
    cum_p = np.asarray(pend[:, 3 * P, :k], dtype=np.float32)      # (48, k)
    total = cum_p[:, -1:]                                         # (48, 1)
    kd = kp * np.exp(np.minimum(total[:, :, None] - cum_p[:, :, None], 0.0))
    vn = up - np.matmul(wkp, r32)
    r32_new = r32 * np.exp(total[:, :, None]) + np.matmul(np.transpose(kd, (0, 2, 1)), vn)
    s_x64 = np.ascontiguousarray(np.transpose(r32_new, (0, 2, 1)), dtype=np.float16)
    return cs3, s_x64


class Tp2Client:
    """Zero-copy SHM + localhost Unix socket RPC client for tp2_worker (Rank 0)."""

    def __init__(self, sock_path: str = "/tmp/tp2_worker_r0.sock", ctrl_shm_name: str = "/tp2_ctrl_r0", timeout: float = 30.0):
        self.sock_path = sock_path
        self.ctrl_shm_name = ctrl_shm_name
        self.timeout = timeout
        self.sock: socket.socket | None = None
        self.mm: mmap.mmap | None = None
        self.emb: np.ndarray | None = None
        self.taps: np.ndarray | None = None
        self.logits: np.ndarray | None = None
        self.xfer: np.ndarray | None = None
        self.T = 8
        self.Lmax = 98304
        self.has_pf64 = False
        self.has_pf128 = False
        self.has_pf256 = False
        self.has_pf384 = False
        self.has_pf768 = False
        self.has_pf1024 = False
        self.has_pf2048 = False
        self.has_pf4096 = False
        self.has_dyn_t8 = False
        self.has_emb_ids = False
        self.has_topk_rdma = False
        self.has_draft_head = False
        self.has_gpu_draft = False
        self.has_multi_slot = False
        self.has_batch2 = False
        self.has_batch4 = False
        self.has_draft_batch = False
        self._pending_commit = False
        self._last_commit_ms = 0.0

    def connect(self) -> dict:
        self.close()
        mm = _open_posix_shm_rw(self.ctrl_shm_name, CTRL_SHM_SIZE)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.sock_path)
        self.mm = mm
        self.sock = s
        self.emb = np.frombuffer(mm, dtype=np.float16, count=TP2_HID * TP2_MAX_T, offset=CTRL_EMB_OFF)
        self.taps = np.frombuffer(mm, dtype=np.float16, count=TP2_MAX_T * TP2_NTAPS * TP2_HID, offset=CTRL_TAPS_OFF).reshape(
            TP2_MAX_T, TP2_NTAPS * TP2_HID
        )
        self.logits = np.frombuffer(mm, dtype=np.float16, count=TP2_MAX_T * TP2_VOCAB, offset=CTRL_LOGITS_OFF).reshape(
            TP2_MAX_T, TP2_VOCAB
        )
        self.xfer = np.frombuffer(mm, dtype=np.uint8, count=CTRL_XFER_BYTES, offset=CTRL_XFER_OFF)
        info = self.ping()
        self.T = info["T"]
        self.Lmax = info["Lmax"]
        self.has_pf64 = info["has_pf64"]
        self.has_pf128 = info["has_pf128"]
        self.has_pf256 = info["has_pf256"]
        self.has_pf384 = info["has_pf384"]
        self.has_pf768 = info["has_pf768"]
        self.has_pf1024 = info["has_pf1024"]
        self.has_pf2048 = info["has_pf2048"]
        self.has_pf4096 = info["has_pf4096"]
        self.has_dyn_t8 = info["has_dyn_t8"]
        self.has_emb_ids = info["has_emb_ids"]
        self.has_topk_rdma = info["has_topk_rdma"]
        self.has_draft_head = info["has_draft_head"]
        self.has_gpu_draft = info["has_gpu_draft"]
        self.has_multi_slot = info["has_multi_slot"]
        self.has_batch2 = info["has_batch2"]
        self.has_batch4 = info["has_batch4"]
        self.has_draft_batch = info["has_draft_batch"]
        return info

    def close(self) -> None:
        self._pending_commit = False
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        self.emb = self.taps = self.logits = self.xfer = None
        if self.mm is not None:
            try:
                self.mm.close()
            except Exception:
                pass
            self.mm = None

    def wait_commit(self) -> float:
        """Complete an in-flight async commit RPC (no-op if none pending)."""
        if not self._pending_commit:
            return 0.0
        assert self.sock is not None, "Tp2Client not connected"
        self._pending_commit = False
        raw = _recv_exact(self.sock, _RESP_STRUCT.size)
        unp = _RESP_STRUCT.unpack(raw)
        if unp[0] != 0:
            raise RuntimeError(f"tp2_worker async commit failed with status={unp[0]}")
        ms = float(unp[39])
        self._last_commit_ms = ms
        return ms

    def _rpc(self, op: int, layer: int = 0, p0: int = 0, count: int = 0, flags: int = 0,
             parent=None, depth=None, commit_path=None) -> tuple:
        assert self.sock is not None, "Tp2Client not connected"
        if self._pending_commit:
            self.wait_commit()
        par = [0] * TP2_MAX_T
        dep = [0] * TP2_MAX_T
        cpa = [0] * TP2_MAX_T
        if parent is not None:
            for i, v in enumerate(parent):
                par[i] = int(v)
        if depth is not None:
            for i, v in enumerate(depth):
                dep[i] = int(v)
        if commit_path is not None:
            for i, v in enumerate(commit_path):
                cpa[i] = int(v)
        pkt = _REQ_STRUCT.pack(op, layer, p0, count, flags, *par, *dep, *cpa)
        self.sock.sendall(pkt)
        raw = _recv_exact(self.sock, _RESP_STRUCT.size)
        unp = _RESP_STRUCT.unpack(raw)
        status = unp[0]
        if status != 0:
            raise RuntimeError(f"tp2_worker op={op} failed with status={status}")
        return unp

    def ping(self) -> dict:
        u = self._rpc(TP2_OP_PING)
        caps = int(u[3])
        return {
            "status": u[0],
            "T": u[1],
            "Lmax": u[2],
            "has_pf64": bool(caps & TP2_CAP_PF64),
            "has_pf128": bool(caps & TP2_CAP_PF128),
            "has_pf256": bool(caps & TP2_CAP_PF256),
            "has_pf384": bool(caps & TP2_CAP_PF384),
            "has_pf768": bool(caps & TP2_CAP_PF768),
            "has_pf1024": bool(caps & TP2_CAP_PF1024),
            "has_pf2048": bool(caps & TP2_CAP_PF2048),
            "has_pf4096": bool(caps & TP2_CAP_PF4096),
            "has_dyn_t8": bool(caps & TP2_CAP_DYN_T8),
            "has_emb_ids": bool(caps & TP2_CAP_EMB_IDS),
            "has_topk_rdma": bool(caps & TP2_CAP_TOPK_RDMA),
            "has_draft_head": bool(caps & TP2_CAP_DRAFT_HEAD),
            "has_gpu_draft": bool(caps & TP2_CAP_GPU_DRAFT),
            "has_multi_slot": bool(caps & TP2_CAP_MULTI_SLOT),
            "has_batch2": bool(caps & TP2_CAP_BATCH2),
            "has_batch4": bool(caps & TP2_CAP_BATCH4),
            "has_draft_batch": bool(caps & TP2_CAP_DRAFT_BATCH),
        }

    def set_slot(self, slot_id: int, need_ctx: int = 0, keep_rows: int = 0, allow_shrink: bool = False) -> int:
        """Switch active resident slot on both Macs (optionally growing or shrinking its KV to need_ctx). Returns slot Lmax."""
        flags = TP2_SLOT_ALLOW_SHRINK if allow_shrink else 0
        u = self._rpc(TP2_OP_SET_SLOT, layer=int(slot_id), p0=int(keep_rows), count=int(need_ctx), flags=flags)
        return int(u[2])

    def clone_slot(self, src_slot: int, dst_slot: int, n_tokens: int, need_ctx: int = 0, use_sys: bool = True) -> tuple[int, float]:
        """Local GPU clone of KV[0..n_tokens) + GDN + drafter ring on both Macs. Returns (dst_Lmax, ms_total)."""
        flags = (int(dst_slot) & 0xFF) | (TP2_CLONE_USE_SYS if use_sys else 0)
        u = self._rpc(TP2_OP_CLONE_SLOT, layer=int(src_slot), p0=int(need_ctx), count=int(n_tokens), flags=flags)
        return int(u[2]), float(u[38])

    def free_slot(self, slot_id: int) -> None:
        """Release KV buffers for an idle resident slot on both Macs."""
        self._rpc(TP2_OP_FREE_SLOT, layer=int(slot_id))

    def save_sys(self, slot_id: int, pos: int) -> float:
        """Save local 48L GDN + 5L drafter 'system' snapshot on both Macs. Returns ms_total."""
        u = self._rpc(TP2_OP_SAVE_SYS, layer=int(slot_id), count=int(pos))
        return float(u[38])

    def verify_batch2(
        self,
        slot_a: int,
        p0_a: int,
        parent_a,
        depth_a,
        tok_a,
        slot_b: int,
        p0_b: int,
        parent_b,
        depth_b,
        tok_b,
        emb_ht: np.ndarray | None = None,
        want_logits: bool = False,
        want_topk: int = 0,
    ) -> dict:
        """Run one batched B=2 x T=8 (=T=16) 64-layer TP2 verify across two resident slots."""
        assert self.sock is not None, "Tp2Client not connected"
        if self._pending_commit:
            self.wait_commit()
        flags = 0
        use_ids = bool(tok_a is not None and tok_b is not None and self.has_emb_ids and emb_ht is None)
        if use_ids:
            flags |= TP2_VFLAG_EMB_IDS
        elif emb_ht is not None:
            assert emb_ht.shape == (TP2_HID, 16), emb_ht.shape
            self.emb.ravel()[: TP2_HID * 16].reshape(TP2_HID, 16)[:] = emb_ht
        use_topk = bool(want_topk and 1 <= want_topk <= 1024 and self.has_topk_rdma and not want_logits)
        if want_logits:
            flags |= TP2_VFLAG_LOGITS
        elif use_topk:
            flags |= TP2_VFLAG_TOPK_RDMA | (int(want_topk) << TP2_VFLAG_TOPK_SHIFT)
        par = [int(v) for v in parent_a[:8]] + [int(v) for v in parent_b[:8]]
        dep = [int(v) for v in depth_a[:8]] + [int(v) for v in depth_b[:8]]
        cpa = ([int(v) for v in tok_a[:8]] + [int(v) for v in tok_b[:8]]) if use_ids else [0] * 16
        layer = (int(slot_a) & 0xFF) | ((int(slot_b) & 0xFF) << 8)
        u = self._rpc(
            TP2_OP_VERIFY_BATCH2,
            layer=layer,
            p0=int(p0_a),
            count=int(p0_b),
            flags=flags,
            parent=par,
            depth=dep,
            commit_path=cpa,
        )
        argmax = np.array(u[4:20], dtype=np.int64)
        maxval = np.array(u[20:36], dtype=np.float32)
        topk_ids = topk_vals = None
        if use_topk:
            k = int(want_topk)
            n_ids_b = 16 * k * 4
            topk_ids = self.xfer[:n_ids_b].view(np.uint32).reshape(16, k)
            topk_vals = self.xfer[n_ids_b : 2 * n_ids_b].view(np.float32).reshape(16, k)
        return {
            "argmax": argmax,
            "maxval": maxval,
            "logits": self.logits[:16] if want_logits else None,
            "topk_ids": topk_ids,
            "topk_vals": topk_vals,
            "taps": self.taps[:16],
            "ms_layers": float(u[36]),
            "ms_head": float(u[37]),
            "ms_total": float(u[38]),
        }

    def commit_batch2(self, slot_a: int, p0_a: int, path_a, slot_b: int, p0_b: int, path_b) -> float:
        """Commit accepted paths for two resident slots in a single Metal 4 CB."""
        pa = list(path_a) if path_a else []
        pb = list(path_b) if path_b else []
        cpa = [int(v) for v in pa] + [0] * (8 - len(pa)) + [int(v) for v in pb] + [0] * (8 - len(pb))
        layer = (int(slot_a) & 0xFF) | ((int(slot_b) & 0xFF) << 8)
        flags = (len(pa) & 0xFF) | ((len(pb) & 0xFF) << 8)
        u = self._rpc(TP2_OP_COMMIT_BATCH2, layer=layer, p0=int(p0_a), count=int(p0_b), flags=flags, commit_path=cpa)
        return float(u[39])

    _B4_VERIFY_HDR = struct.Struct("<32I32i32i4I4I")
    _B4_DRAFT_HDR = struct.Struct("<16I4i32I")

    def verify_batch4(
        self,
        slot_ids: list[int],
        p0s: list[int],
        parents: list,
        depths: list,
        toks: list,
        want_topk: int = 0,
    ) -> dict:
        """Run one batched B=2..4 x T=8 (=T=32) 64-layer TP2 verify across up to 4 resident slots."""
        assert self.sock is not None, "Tp2Client not connected"
        if self._pending_commit:
            self.wait_commit()
        B = len(slot_ids)
        assert 2 <= B <= 4, B
        flags = TP2_VFLAG_EMB_IDS
        use_topk = bool(want_topk and 1 <= want_topk <= 1024 and self.has_topk_rdma)
        if use_topk:
            flags |= TP2_VFLAG_TOPK_RDMA | (int(want_topk) << TP2_VFLAG_TOPK_SHIFT)
        tok32 = [0] * 32
        par32 = [0] * 32
        dep32 = [0] * 32
        p0_4 = [0] * 4
        sid_4 = [0] * 4
        for b in range(4):
            bi = b if b < B else 0
            sid_4[b] = int(slot_ids[bi])
            p0_4[b] = int(p0s[bi])
            for j in range(8):
                tok32[b * 8 + j] = int(toks[bi][j])
                par32[b * 8 + j] = int(parents[bi][j])
                dep32[b * 8 + j] = int(depths[bi][j])
        hdr = self._B4_VERIFY_HDR.pack(*tok32, *par32, *dep32, *p0_4, *sid_4)
        self.xfer[: len(hdr)] = np.frombuffer(hdr, dtype=np.uint8)
        u = self._rpc(TP2_OP_VERIFY_BATCH4, count=B, flags=flags)
        n_tok = B * 8
        argmax = self.xfer[:128].view(np.uint32)[:n_tok].astype(np.int64, copy=True)
        maxval = self.xfer[128:256].view(np.float32)[:n_tok].copy()
        topk_ids = topk_vals = None
        if use_topk:
            k = int(want_topk)
            n_ids_b = 32 * k * 4
            topk_ids = self.xfer[256 : 256 + n_ids_b].view(np.uint32).reshape(32, k)[:n_tok].copy()
            topk_vals = self.xfer[256 + n_ids_b : 256 + 2 * n_ids_b].view(np.float32).reshape(32, k)[:n_tok].copy()
        return {
            "argmax": argmax,
            "maxval": maxval,
            "logits": None,
            "topk_ids": topk_ids,
            "topk_vals": topk_vals,
            "ms_layers": float(u[36]),
            "ms_head": float(u[37]),
            "ms_total": float(u[38]),
        }

    def draft_batch(
        self,
        slot_ids: list[int],
        p0s: list[int],
        anc_ids: list[int],
        commit_p0s: list[int],
        commit_paths: list[list[int] | None],
        top_k: int = 16,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Run batched B=2 (T=16) or B=3..4 (T=32) 5L TP2 GPU drafter + fused COMMIT_BATCH + packed head_T16."""
        assert self.sock is not None, "Tp2Client not connected"
        if self._pending_commit:
            self.wait_commit()
        B = len(slot_ids)
        assert 2 <= B <= 4, B
        k = max(1, min(32, int(top_k)))
        flags = (k << TP2_DFLAG_TOPK_SHIFT)
        any_cm = any(cp is not None and len(cp) > 0 for cp in commit_paths)
        if any_cm:
            flags |= TP2_DFLAG_COMMIT
        sid_4 = [0] * 4
        p0_4 = [0] * 4
        cp0_4 = [0] * 4
        nr_4 = [0] * 4
        anc_4 = [0] * 4
        cpath32 = [0] * 32
        for b in range(B):
            sid_4[b] = int(slot_ids[b])
            p0_4[b] = int(p0s[b])
            cp0_4[b] = int(commit_p0s[b])
            anc_4[b] = int(anc_ids[b])
            cp = list(commit_paths[b]) if commit_paths[b] else []
            nr_4[b] = min(8, len(cp))
            for j in range(nr_4[b]):
                cpath32[b * 8 + j] = int(cp[j])
        hdr = self._B4_DRAFT_HDR.pack(*sid_4, *p0_4, *cp0_4, *nr_4, *anc_4, *cpath32)
        self.xfer[: len(hdr)] = np.frombuffer(hdr, dtype=np.uint8)
        u = self._rpc(TP2_OP_DRAFT_BATCH, count=B, flags=flags)
        tot_rows = B * 7
        ids_b = tot_rows * k * 4
        xf = self.xfer
        ids_tk = xf[:ids_b].view(np.uint32).reshape(B, 7, k).astype(np.int32, copy=True)
        vals_tk = xf[ids_b : 2 * ids_b].view(np.float32).reshape(B, 7, k).copy()
        r_off = 2 * ids_b
        r_b = B * 8 * 4
        r_out = xf[r_off : r_off + r_b].view(np.float32).reshape(B, 8).copy()
        hp_off = r_off + r_b
        hp_b = B * 7 * 256 * 2
        hp_out = xf[hp_off : hp_off + hp_b].view(np.float16).reshape(B, 7, 256).copy()
        prof = {
            "lay_ms": float(u[36]),
            "head_ms": float(u[37]),
            "tot_ms": float(u[38]),
            "cm_ms": float(u[39]),
        }
        return ids_tk, vals_tk, r_out, hp_out, prof

    def draft_sync_ring(self, ring, slot_pos: np.ndarray) -> float:
        """Sync Python CoreAIDrafter KV ring (slot_pos + 5L K/V) to TP2 Metal 4 GPU drafter on both Macs."""
        sp = np.ascontiguousarray(slot_pos, dtype=np.int64)
        if not np.any(sp >= 0):
            u = self._rpc(TP2_OP_DRAFT_SYNC, flags=1)
            return float(u[38])
        xf = self.xfer
        sp_b = 2048 * 8
        kv_b = 4 * 2048 * 128 * 2
        xf[:sp_b] = sp.view(np.uint8)
        off = sp_b
        for l in range(5):
            rk, rv = ring[l]
            for arr in (rk[0:4], rv[0:4], rk[4:8], rv[4:8]):
                b = np.ascontiguousarray(arr, dtype=np.float16).view(np.uint8).ravel()
                xf[off : off + kv_b] = b
                off += kv_b
        u = self._rpc(TP2_OP_DRAFT_SYNC, flags=0)
        return float(u[38])

    def draft_step(
        self,
        anchor: int,
        p0: int,
        anchor_emb: np.ndarray | None = None,
        commit_p0: int = 0,
        commit_path=None,
        xfer_rows=None,
        top_k: int = 16,
        ingest_only: bool = False,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, dict]:
        """Run full 5-layer TP2 Metal 4 GPU DFlash2 drafter + direct 2-ANE head_T8 + optional fused commit."""
        flags = (int(top_k) & 0xFF) << TP2_DFLAG_TOPK_SHIFT
        parent = None
        cpa = None
        count = 0
        layer = 0
        if ingest_only:
            flags |= TP2_DFLAG_INGEST_ONLY
        if commit_path is not None and len(commit_path) > 0:
            flags |= TP2_DFLAG_COMMIT
            layer = int(commit_p0)
            count = len(commit_path)
            cpa = commit_path
        elif xfer_rows is not None and len(xfer_rows) > 0:
            flags |= TP2_DFLAG_XFER_TAPS
            count = len(xfer_rows)
            parent = [int(pos_) for _, pos_ in xfer_rows]
            xf_b = count * 12800 * 2
            r0_v = self.xfer[:xf_b].view(np.float16).reshape(count, 12800)
            r1_v = self.xfer[xf_b : 2 * xf_b].view(np.float16).reshape(count, 12800)
            for j, (f_, _) in enumerate(xfer_rows):
                fa = np.asarray(f_, dtype=np.float16).reshape(-1)
                r0_v[j] = fa[:12800]
                r1_v[j] = fa[12800:25600]
        depth = None
        if not ingest_only:
            if self.has_emb_ids:
                depth = [int(anchor)]
            else:
                depth = [-1]
                assert anchor_emb is not None
                self.emb[:TP2_HID] = np.asarray(anchor_emb, dtype=np.float16).reshape(-1)
        u = self._rpc(
            TP2_OP_DRAFT_STEP,
            layer=layer,
            p0=int(p0),
            count=count,
            flags=flags,
            parent=parent,
            depth=depth,
            commit_path=cpa,
        )
        prof = {
            "gpu_ms": float(u[36]),
            "head_ms": float(u[37]),
            "cm_ms": float(u[39]),
            "tot_ms": float(u[38]),
        }
        if ingest_only:
            return None, None, None, None, prof
        n = 7 * int(top_k)
        ids = self.xfer[: n * 4].view(np.uint32).reshape(7, int(top_k))
        vals = self.xfer[n * 4 : n * 8].view(np.float32).reshape(7, int(top_k))
        r_out = self.xfer[n * 8 : n * 8 + 32].view(np.float32)[:7]
        hp_out = self.xfer[n * 8 + 32 : n * 8 + 32 + 7 * 256 * 2].view(np.float16).reshape(7, 256)
        return ids, vals, r_out, hp_out, prof

    def draft_head(self, n_depth: int = 7, top_k: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """Run distributed 2-ANE shared draft head (head_T8 on R0+R1) on ctrl->emb [5120, 8] fp16 -> (ids, vals) [n_depth, top_k]."""
        self.draft_head_async(n_depth, top_k)
        return self.draft_head_wait(n_depth, top_k)

    def draft_head_async(self, n_depth: int = 7, top_k: int = 16) -> None:
        """Send TP2_OP_DRAFT_HEAD RPC without blocking so CPU ring-commit overlaps 2-ANE head_T8."""
        assert self.sock is not None, "Tp2Client not connected"
        if self._pending_commit:
            self.wait_commit()
        par = [0] * TP2_MAX_T
        dep = [0] * TP2_MAX_T
        cpa = [0] * TP2_MAX_T
        pkt = _REQ_STRUCT.pack(TP2_OP_DRAFT_HEAD, 0, 0, int(n_depth), int(top_k), *par, *dep, *cpa)
        self.sock.sendall(pkt)

    def draft_head_wait(self, n_depth: int = 7, top_k: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """Wait for an in-flight TP2_OP_DRAFT_HEAD response."""
        assert self.sock is not None, "Tp2Client not connected"
        raw = _recv_exact(self.sock, _RESP_STRUCT.size)
        unp = _RESP_STRUCT.unpack(raw)
        if unp[0] != 0:
            raise RuntimeError(f"tp2_worker draft_head failed with status={unp[0]}")
        n = int(n_depth) * int(top_k)
        ids = self.xfer[: n * 4].view(np.uint32).reshape(int(n_depth), int(top_k))
        vals = self.xfer[n * 4 : n * 8].view(np.float32).reshape(int(n_depth), int(top_k))
        return ids, vals

    def reset(self, scrub_kv: bool = False) -> None:
        self._rpc(TP2_OP_RESET, flags=1 if scrub_kv else 0)

    def quit(self) -> None:
        try:
            self._rpc(TP2_OP_QUIT)
        finally:
            self.close()

    def push_gdn_layer(self, layer: int, cs0: np.ndarray, s0_x64: np.ndarray, cs1: np.ndarray, s1_x64: np.ndarray) -> None:
        xf = self.xfer
        off = 0
        for arr in (cs0, s0_x64, cs1, s1_x64):
            b = np.ascontiguousarray(arr).view(np.uint8).ravel()
            xf[off : off + b.size] = b
            off += b.size
        assert off == 2 * TP2_GDN_RANK_BYTES
        self._rpc(TP2_OP_PUSH_GDN, layer=layer)

    def pull_gdn_layer(self, layer: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._rpc(TP2_OP_PULL_GDN, layer=layer)
        xf = self.xfer
        o0 = 0
        o1 = TP2_GDN_CS_BYTES
        o2 = TP2_GDN_RANK_BYTES
        o3 = o2 + TP2_GDN_CS_BYTES
        cs0 = xf[o0:o1].view(np.float32).reshape(3, 5120).copy()
        s0 = xf[o1:o2].view(np.float16).reshape(24, 128, 128).copy()
        cs1 = xf[o2:o3].view(np.float32).reshape(3, 5120).copy()
        s1 = xf[o3 : o2 + TP2_GDN_RANK_BYTES].view(np.float16).reshape(24, 128, 128).copy()
        return cs0, s0, cs1, s1

    def push_kv_chunk(self, layer: int, p0: int,
                      k0: np.ndarray, ks0: np.ndarray, v0: np.ndarray, vs0: np.ndarray,
                      k1: np.ndarray, ks1: np.ndarray, v1: np.ndarray, vs1: np.ndarray) -> None:
        nrows = int(k0.shape[2])
        assert 0 < nrows <= TP2_KV_MAX_CHUNK
        xf = self.xfer
        off = 0
        for arr in (k0, ks0, v0, vs0, k1, ks1, v1, vs1):
            b = np.ascontiguousarray(arr).view(np.uint8).ravel()
            xf[off : off + b.size] = b
            off += b.size
        self._rpc(TP2_OP_PUSH_KV, layer=layer, p0=p0, count=nrows)

    def pull_kv_chunk(self, layer: int, p0: int, nrows: int):
        assert 0 < nrows <= TP2_KV_MAX_CHUNK
        self._rpc(TP2_OP_PULL_KV, layer=layer, p0=p0, count=nrows)
        xf = self.xfer
        k8_b = 2 * 256 * nrows
        ks_b = 2 * nrows * 2
        v8_b = 2 * nrows * 256
        vs_b = 2 * nrows * 2
        rb = k8_b + ks_b + v8_b + vs_b

        def unpack(base: int):
            k = xf[base : base + k8_b].view(np.int8).reshape(2, 256, nrows)
            ks = xf[base + k8_b : base + k8_b + ks_b].view(np.float16).reshape(2, nrows)
            v = xf[base + k8_b + ks_b : base + k8_b + ks_b + v8_b].view(np.int8).reshape(2, nrows, 256)
            vs = xf[base + k8_b + ks_b + v8_b : base + rb].view(np.float16).reshape(2, nrows)
            return k, ks, v, vs

        return unpack(0), unpack(rb)

    def verify_async(self, p0: int, parent, depth, emb_ht: np.ndarray | None,
                     want_logits: bool = False, want_topk: int = 0, T_override: int | None = None,
                     tok_ids=None) -> tuple[int, bool, int, bool]:
        """Send TP2_OP_VERIFY without blocking so m6 ANE can speculatively pre-draft during 64L GPU verify."""
        assert self.sock is not None, "Tp2Client not connected"
        if self._pending_commit:
            self.wait_commit()
        T = int(T_override) if T_override is not None else self.T
        flags = 0
        use_ids = bool(tok_ids is not None and self.has_emb_ids)
        if use_ids:
            flags |= TP2_VFLAG_EMB_IDS
        elif emb_ht is not None:
            assert emb_ht.shape == (TP2_HID, T), (emb_ht.shape, T)
            self.emb.ravel()[: TP2_HID * T].reshape(TP2_HID, T)[:] = emb_ht
        use_topk = bool(want_topk and 1 <= want_topk <= 1024 and self.has_topk_rdma and not want_logits)
        if want_logits:
            flags |= TP2_VFLAG_LOGITS
        elif use_topk:
            flags |= TP2_VFLAG_TOPK_RDMA | (int(want_topk) << TP2_VFLAG_TOPK_SHIFT)
        par = [0] * TP2_MAX_T
        dep = [0] * TP2_MAX_T
        cpa = [0] * TP2_MAX_T
        for i, v in enumerate(parent):
            par[i] = int(v)
        for i, v in enumerate(depth):
            dep[i] = int(v)
        if use_ids and tok_ids is not None:
            for i, v in enumerate(tok_ids):
                cpa[i] = int(v)
        pkt = _REQ_STRUCT.pack(TP2_OP_VERIFY, 0, int(p0), T, flags, *par, *dep, *cpa)
        self.sock.sendall(pkt)
        return T, want_logits, int(want_topk) if use_topk else 0, use_topk

    def verify_wait(self, meta: tuple[int, bool, int, bool]) -> dict:
        """Complete an in-flight verify_async() RPC."""
        assert self.sock is not None, "Tp2Client not connected"
        T, want_logits, k, use_topk = meta
        raw = _recv_exact(self.sock, _RESP_STRUCT.size)
        u = _RESP_STRUCT.unpack(raw)
        if u[0] != 0:
            raise RuntimeError(f"tp2_worker op={TP2_OP_VERIFY} failed with status={u[0]}")
        argmax = np.array(u[4 : 4 + T], dtype=np.int64)
        maxval = np.array(u[20 : 20 + T], dtype=np.float32)
        ms_layers, ms_head, ms_total = u[36], u[37], u[38]
        topk_ids = topk_vals = None
        if use_topk:
            n_ids_b = T * k * 4
            topk_ids = self.xfer[:n_ids_b].view(np.uint32).reshape(T, k)
            topk_vals = self.xfer[n_ids_b : 2 * n_ids_b].view(np.float32).reshape(T, k)
        return {
            "argmax": argmax,
            "maxval": maxval,
            "logits": self.logits[:T] if want_logits else None,
            "topk_ids": topk_ids,
            "topk_vals": topk_vals,
            "taps": self.taps[:T],
            "ms_layers": ms_layers,
            "ms_head": ms_head,
            "ms_total": ms_total,
        }

    def verify(self, p0: int, parent, depth, emb_ht: np.ndarray | None,
               want_logits: bool = False, want_topk: int = 0, T_override: int | None = None,
               tok_ids=None) -> dict:
        meta = self.verify_async(p0, parent, depth, emb_ht, want_logits=want_logits, want_topk=want_topk,
                                 T_override=T_override, tok_ids=tok_ids)
        return self.verify_wait(meta)

    def commit(self, p0: int, commit_path) -> float:
        u = self._rpc(TP2_OP_COMMIT, p0=p0, count=len(commit_path), commit_path=commit_path)
        return float(u[39])

    def commit_async(self, p0: int, commit_path) -> None:
        """Fire TP2_OP_COMMIT without blocking so GPU commit overlaps with the next cycle's ANE drafter."""
        assert self.sock is not None, "Tp2Client not connected"
        if self._pending_commit:
            self.wait_commit()
        par = [0] * TP2_MAX_T
        dep = [0] * TP2_MAX_T
        cpa = [0] * TP2_MAX_T
        for i, v in enumerate(commit_path):
            cpa[i] = int(v)
        pkt = _REQ_STRUCT.pack(TP2_OP_COMMIT, 0, int(p0), len(commit_path), 0, *par, *dep, *cpa)
        self.sock.sendall(pkt)
        self._pending_commit = True

    def prefill64(self, p0: int, emb_ht: np.ndarray, nv: int | None = None,
                  want_logits: bool = False, want_taps: bool = False) -> dict:
        """Run one Option B T=64 TP2 prefill block (in-place GDN + KV update, arbitrary p0, nv=1..64)."""
        assert emb_ht.ndim == 2 and emb_ht.shape[0] == TP2_HID, emb_ht.shape
        n_cols = int(emb_ht.shape[1])
        nv = n_cols if nv is None else int(nv)
        assert 1 <= nv <= TP2_PF_T and n_cols <= TP2_PF_T, (nv, n_cols)
        if self._pending_commit:
            self.wait_commit()
        buf = self.xfer[: TP2_HID * TP2_PF_T * 2].view(np.float16).reshape(TP2_HID, TP2_PF_T)
        if n_cols == TP2_PF_T:
            buf[:] = emb_ht
        else:
            buf[:, :n_cols] = emb_ht
            buf[:, n_cols:] = 0
        flags = (1 if want_logits else 0) | (2 if want_taps else 0)
        u = self._rpc(TP2_OP_PREFILL64, p0=p0, count=nv, flags=flags)
        taps = None
        if want_taps:
            n_el = nv * TP2_NTAPS * TP2_HID
            taps = self.xfer[: n_el * 2].view(np.float16).reshape(nv, TP2_NTAPS * TP2_HID)
        return {
            "argmax": int(u[4]),
            "maxval": float(u[20]),
            "logits": self.logits[0] if want_logits else None,
            "taps": taps,
            "ms_layers": float(u[36]),
            "ms_head": float(u[37]),
            "ms_total": float(u[38]),
        }

    def prefill128(self, p0: int, emb_ht_a: np.ndarray, emb_ht_b: np.ndarray, nv_tot: int,
                   want_logits: bool = False, want_taps: bool = False) -> dict:
        """Run 2-stream pipelined 2xT=64 TP2 prefill (65..128 tokens, overlaps ALL RDMA + ANE + GPU!)."""
        assert TP2_PF_T < nv_tot <= 2 * TP2_PF_T, nv_tot
        assert emb_ht_a.shape == (TP2_HID, TP2_PF_T), emb_ht_a.shape
        assert emb_ht_b.ndim == 2 and emb_ht_b.shape[0] == TP2_HID and emb_ht_b.shape[1] <= TP2_PF_T, emb_ht_b.shape
        if self._pending_commit:
            self.wait_commit()
        pf_b = TP2_HID * TP2_PF_T * 2
        buf_a = self.xfer[:pf_b].view(np.float16).reshape(TP2_HID, TP2_PF_T)
        buf_b = self.xfer[pf_b : 2 * pf_b].view(np.float16).reshape(TP2_HID, TP2_PF_T)
        buf_a[:] = emb_ht_a
        nb = int(emb_ht_b.shape[1])
        if nb == TP2_PF_T:
            buf_b[:] = emb_ht_b
        else:
            buf_b[:, :nb] = emb_ht_b
            buf_b[:, nb:] = 0
        flags = (1 if want_logits else 0) | (2 if want_taps else 0)
        u = self._rpc(TP2_OP_PREFILL128, p0=p0, count=nv_tot, flags=flags)
        taps = None
        if want_taps:
            n_el = nv_tot * TP2_NTAPS * TP2_HID
            taps = self.xfer[: n_el * 2].view(np.float16).reshape(nv_tot, TP2_NTAPS * TP2_HID)
        return {
            "argmax": int(u[4]),
            "maxval": float(u[20]),
            "logits": self.logits[0] if want_logits else None,
            "taps": taps,
            "ms_layers": float(u[36]),
            "ms_head": float(u[37]),
            "ms_total": float(u[38]),
        }

    def prefill256(self, p0: int, emb_hts: list[np.ndarray], nv_tot: int,
                   want_logits: bool = False, want_taps: bool = False) -> dict:
        """Run 4-stream pipelined 4xT=64 TP2 prefill (193..256 tokens, optional taps; max GPU||ANE||RDMA overlap!)."""
        assert 3 * TP2_PF_T < nv_tot <= 4 * TP2_PF_T, nv_tot
        assert len(emb_hts) == 4
        if self._pending_commit:
            self.wait_commit()
        pf_b = TP2_HID * TP2_PF_T * 2
        for s in range(4):
            arr = emb_hts[s]
            buf = self.xfer[s * pf_b : (s + 1) * pf_b].view(np.float16).reshape(TP2_HID, TP2_PF_T)
            nc = int(arr.shape[1])
            if nc == TP2_PF_T:
                buf[:] = arr
            else:
                buf[:, :nc] = arr
                buf[:, nc:] = 0
        flags = (1 if want_logits else 0) | (2 if want_taps else 0)
        u = self._rpc(TP2_OP_PREFILL256, p0=p0, count=nv_tot, flags=flags)
        taps = None
        if want_taps:
            n_el = nv_tot * TP2_NTAPS * TP2_HID
            taps = self.xfer[: n_el * 2].view(np.float16).reshape(nv_tot, TP2_NTAPS * TP2_HID)
        return {
            "argmax": int(u[4]),
            "maxval": float(u[20]),
            "logits": self.logits[0] if want_logits else None,
            "taps": taps,
            "ms_layers": float(u[36]),
            "ms_head": float(u[37]),
            "ms_total": float(u[38]),
        }

    def prefill768(self, p0: int, emb_ht_pairs: list[np.ndarray], nv_tot: int,
                   want_logits: bool = False, want_taps: bool = False) -> dict:
        """Run NPxT_GPU=128 (NP=2..6, 129..768 tokens) cross-layer pipelined TP2 prefill with optional taps."""
        np_cnt = (nv_tot + 127) // 128
        assert 128 < nv_tot <= 6 * 128 and 2 <= np_cnt <= 6, (nv_tot, np_cnt)
        assert len(emb_ht_pairs) == np_cnt
        if self._pending_commit:
            self.wait_commit()
        pair_b = TP2_HID * 128 * 2
        for p in range(np_cnt):
            arr = emb_ht_pairs[p]
            buf = self.xfer[p * pair_b : (p + 1) * pair_b].view(np.float16).reshape(TP2_HID, 128)
            nc = int(arr.shape[1])
            if nc == 128:
                buf[:] = arr
            else:
                buf[:, :nc] = arr
                buf[:, nc:] = 0
        flags = (1 if want_logits else 0) | (2 if want_taps else 0)
        u = self._rpc(TP2_OP_PREFILL768, p0=p0, count=nv_tot, flags=flags)
        taps = None
        if want_taps:
            n_el = nv_tot * TP2_NTAPS * TP2_HID
            taps = self.xfer[: n_el * 2].view(np.float16).reshape(nv_tot, TP2_NTAPS * TP2_HID)
        return {
            "argmax": int(u[4]),
            "maxval": float(u[20]),
            "logits": self.logits[0] if want_logits else None,
            "taps": taps,
            "ms_layers": float(u[36]),
            "ms_head": float(u[37]),
            "ms_total": float(u[38]),
        }

    def prefill1024(self, p0: int, emb_ht_quads: list[np.ndarray], nv_tot: int,
                    want_logits: bool = False, want_taps: bool = False) -> dict:
        """Run NP4xT_GPU=256 + Ffn4 (NP4=2..4, 257..1024 tokens) cross-layer pipelined TP2 prefill with optional taps."""
        np4 = (nv_tot + 255) // 256
        assert 256 < nv_tot <= 4 * 256 and 2 <= np4 <= 4, (nv_tot, np4)
        assert len(emb_ht_quads) == np4
        if self._pending_commit:
            self.wait_commit()
        quad_b = TP2_HID * 256 * 2
        for p in range(np4):
            arr = emb_ht_quads[p]
            buf = self.xfer[p * quad_b : (p + 1) * quad_b].view(np.float16).reshape(TP2_HID, 256)
            nc = int(arr.shape[1])
            if nc == 256:
                buf[:] = arr
            else:
                buf[:, :nc] = arr
                buf[:, nc:] = 0
        flags = (1 if want_logits else 0) | (2 if want_taps else 0)
        u = self._rpc(TP2_OP_PREFILL1024, p0=p0, count=nv_tot, flags=flags)
        taps = None
        if want_taps:
            n_el = nv_tot * TP2_NTAPS * TP2_HID
            taps = self.xfer[: n_el * 2].view(np.float16).reshape(nv_tot, TP2_NTAPS * TP2_HID)
        return {
            "argmax": int(u[4]),
            "maxval": float(u[20]),
            "logits": self.logits[0] if want_logits else None,
            "taps": taps,
            "ms_layers": float(u[36]),
            "ms_head": float(u[37]),
            "ms_total": float(u[38]),
        }

    def prefill2048(self, p0: int, emb_ht_octs: list[np.ndarray] | None, nv_tot: int,
                    want_logits: bool = False, want_taps: bool = False,
                    token_ids: np.ndarray | None = None,
                    layer_start: int = 0, layer_end: int = 0) -> dict:
        """Run NP8xT_GPU=512 + Ffn8_1io (NP8=2..8, 513..4096 tok) cross-layer pipelined TP2 prefill (full taps up to 4096 tok!).
        Optional layer_start/layer_end run a contiguous layer slice (0, 0 = full 64 layers) so decode cycles
        can interleave between ~275 ms prefill micro-slices with zero throughput loss."""
        max_np8 = 8 if self.has_pf4096 else 4
        np8 = (nv_tot + 511) // 512
        assert 512 < nv_tot <= max_np8 * 512 and 2 <= np8 <= max_np8, (nv_tot, np8, max_np8)
        if self._pending_commit:
            self.wait_commit()
        flags = (1 if want_logits else 0) | (2 if want_taps else 0)
        if layer_start == 0:
            if token_ids is not None and self.has_emb_ids:
                ids32 = np.ascontiguousarray(token_ids, dtype=np.int32)
                assert ids32.size == nv_tot, (ids32.size, nv_tot)
                self.xfer[: nv_tot * 4].view(np.int32)[:] = ids32
                flags |= TP2_PFLAG_IDS
            else:
                assert emb_ht_octs is not None and len(emb_ht_octs) == np8
                oct_b = TP2_HID * 512 * 2
                for p in range(np8):
                    arr = emb_ht_octs[p]
                    buf = self.xfer[p * oct_b : (p + 1) * oct_b].view(np.float16).reshape(TP2_HID, 512)
                    nc = int(arr.shape[1])
                    if nc == 512:
                        buf[:] = arr
                    else:
                        buf[:, :nc] = arr
                        buf[:, nc:] = 0
        layer_arg = (int(layer_start) & 0xFF) | ((int(layer_end) & 0xFF) << 8)
        is_final_slice = (layer_end == 0 or layer_end >= 64)
        u = self._rpc(TP2_OP_PREFILL2048, layer=layer_arg, p0=p0, count=nv_tot, flags=flags)
        taps = None
        if want_taps and is_final_slice:
            n_el = nv_tot * TP2_NTAPS * TP2_HID
            taps = self.xfer[: n_el * 2].view(np.float16).reshape(nv_tot, TP2_NTAPS * TP2_HID)
        return {
            "argmax": int(u[4]),
            "maxval": float(u[20]),
            "logits": self.logits[0] if (want_logits and is_final_slice) else None,
            "taps": taps,
            "ms_layers": float(u[36]),
            "ms_head": float(u[37]),
            "ms_total": float(u[38]),
        }


# ---- Bridge <-> TP2 State Handover ---------------------------------------------------------------------------------
def _kv_segments(mb):
    import qwen38_kv_cache as KC
    if getattr(mb, "kv_seg", 0):
        return KC.seg_starts(mb.kv_seg, mb.cap(mb.ctx))
    return [0, mb.cap(mb.ctx)]


def push_state_from_bridge(cli: Tp2Client, mb, r0: int, r1: int) -> tuple[float, float]:
    """Push all 48 GDN states (folding mb.pending if >0) and KV rows [r0, r1) from CoreAIQwenBridge -> TP2."""
    t0 = time.perf_counter()
    pending = int(getattr(mb, "pending", 0))
    for ci, ch in enumerate(mb.chunks):
        w = ch["curw"]
        l0 = ch["layers"][0]
        for j in ch["gdn_j"]:
            L = l0 + j
            cs3, s_x64 = commit_pending_gdn_np(w[f"rec{j}"], w[f"pend{j}"], w[f"conv{j}"], pending)
            cs0 = np.concatenate([cs3[:, 0:1024], cs3[:, 2048:3072], cs3[:, 4096:7168]], axis=1)
            cs1 = np.concatenate([cs3[:, 1024:2048], cs3[:, 3072:4096], cs3[:, 7168:10240]], axis=1)
            cli.push_gdn_layer(L, cs0, s_x64[0:24], cs1, s_x64[24:48])
    t1 = time.perf_counter()
    if r1 > r0:
        starts = _kv_segments(mb)
        for ci, ch in enumerate(mb.chunks):
            kv = mb.kv[ci]
            l0 = ch["layers"][0]
            for j in ch["att_j"]:
                L = l0 + j
                for gi in range(len(starts) - 1):
                    s0, s1 = starts[gi], starts[gi + 1]
                    a, b = max(r0, s0), min(r1, s1)
                    if a >= b:
                        continue
                    kn = kv[f"k{j}_{gi}"][1]
                    ksn = kv[f"ks{j}_{gi}"][1]
                    vn = kv[f"v{j}_{gi}"][1]
                    vsn = kv[f"vs{j}_{gi}"][1]
                    p = a
                    while p < b:
                        cn = min(TP2_KV_MAX_CHUNK, b - p)
                        sl = slice(p - s0, p - s0 + cn)
                        cli.push_kv_chunk(
                            L, p,
                            kn[0:2, :, sl], ksn[0:2, sl], vn[0:2, sl, :], vsn[0:2, sl],
                            kn[2:4, :, sl], ksn[2:4, sl], vn[2:4, sl, :], vsn[2:4, sl],
                        )
                        p += cn
    t2 = time.perf_counter()
    return 1e3 * (t1 - t0), 1e3 * (t2 - t1)


def pull_state_to_bridge(cli: Tp2Client, mb, r0: int, r1: int) -> tuple[float, float]:
    """Pull all 48 GDN states and newly decoded KV rows [r0, r1) from TP2 -> CoreAIQwenBridge (pending=0)."""
    t0 = time.perf_counter()
    for ci, ch in enumerate(mb.chunks):
        w = ch["curw"]
        l0 = ch["layers"][0]
        for j in ch["gdn_j"]:
            L = l0 + j
            cs0, s0, cs1, s1 = cli.pull_gdn_layer(L)
            conv = w[f"conv{j}"]
            conv[:] = 0
            conv[:3, 0:1024] = cs0[:, 0:1024]
            conv[:3, 1024:2048] = cs1[:, 0:1024]
            conv[:3, 2048:3072] = cs0[:, 1024:2048]
            conv[:3, 3072:4096] = cs1[:, 1024:2048]
            conv[:3, 4096:7168] = cs0[:, 2048:5120]
            conv[:3, 7168:10240] = cs1[:, 2048:5120]
            rec = w[f"rec{j}"]
            rec[0:24] = np.transpose(s0, (0, 2, 1))
            rec[24:48] = np.transpose(s1, (0, 2, 1))
            w[f"pend{j}"][:] = 0
    mb.pending = 0
    t1 = time.perf_counter()
    if r1 > r0:
        starts = _kv_segments(mb)
        for ci, ch in enumerate(mb.chunks):
            kv = mb.kv[ci]
            l0 = ch["layers"][0]
            for j in ch["att_j"]:
                L = l0 + j
                for gi in range(len(starts) - 1):
                    s0, s1 = starts[gi], starts[gi + 1]
                    a, b = max(r0, s0), min(r1, s1)
                    if a >= b:
                        continue
                    kn = kv[f"k{j}_{gi}"][1]
                    ksn = kv[f"ks{j}_{gi}"][1]
                    vn = kv[f"v{j}_{gi}"][1]
                    vsn = kv[f"vs{j}_{gi}"][1]
                    p = a
                    while p < b:
                        cn = min(TP2_KV_MAX_CHUNK, b - p)
                        sl = slice(p - s0, p - s0 + cn)
                        (k0, ks0, v0, vs0), (k1, ks1, v1, vs1) = cli.pull_kv_chunk(L, p, cn)
                        kn[0:2, :, sl] = k0
                        ksn[0:2, sl] = ks0
                        vn[0:2, sl, :] = v0
                        vsn[0:2, sl] = vs0
                        kn[2:4, :, sl] = k1
                        ksn[2:4, sl] = ks1
                        vn[2:4, sl, :] = v1
                        vsn[2:4, sl] = vs1
                        p += cn
    t2 = time.perf_counter()
    return 1e3 * (t1 - t0), 1e3 * (t2 - t1)


# ---- v8_server.py Verifier Hook ------------------------------------------------------------------------------------
class Tp2Verifier:
    def __init__(self, eng, log=print):
        import torch
        import tree_verify as TV

        self.TV = TV
        self.e, self.mb, self.log = eng, eng.model, log
        self.sock_path = os.environ.get("TP2_SOCK", "/tmp/tp2_worker_r0.sock")
        self.ctrl_shm = os.environ.get("TP2_CTRL_SHM", "/tp2_ctrl_r0")
        self.use_tree = os.environ.get("TP2_TREE", "1") == "1"
        self.topc = int(os.environ.get("TP2_TOPC", "4"))
        self.tau = float(os.environ.get("TP2_TAU", "1.5"))
        self.allow_sampled = os.environ.get("TP2_SAMPLED", "1") == "1"
        self.use_topk_rdma = os.environ.get("TP2_TOPK_RDMA", "1") == "1"
        self.async_commit = os.environ.get("TP2_ASYNC_COMMIT", "1") == "1"
        self.draft_gap = float(os.environ.get("TP2_DRAFT_GAP_MS", "0")) / 1e3
        self.dyn_min_depth = int(os.environ.get("TP2_DYN_MIN_DEPTH", "5"))
        self.want_gpu_draft = os.environ.get("TP2_GPU_DRAFTER", "1") == "1"
        self.gpu_extend16 = os.environ.get("TP2_EXTEND16", "0") == "1"
        self.gpu_extend_prob = float(os.environ.get("TP2_EXTEND_PROB", "0.85"))
        self.gpu_extend_max_pos = int(os.environ.get("TP2_EXTEND_MAX_POS", "98304"))
        self._deferred_commit: tuple[int, list[int]] | None = None
        self._gpu_draft_pos = -1
        self._d_ring_gen = 0
        self._gpu_ring_gen = -1
        self._gd_prof = os.environ.get("TP2_DRAFT_PROF", "0") == "1"
        self._gd_prof_cnt = 0
        self._gd_prof_sum = [0.0] * 5  # gpu, head, cm, tree, tot
        self.spec_draft = int(os.environ.get("TP2_SPEC_DRAFT", "0"))
        self.spec_cands = int(os.environ.get("TP2_SPEC_CANDS", "1"))
        self.spec_prob = float(os.environ.get("TP2_SPEC_PROB", "0.35"))
        self._spec_pos = -1
        self._spec_map: dict[int, tuple] = {}
        self.retry_s = float(os.environ.get("TP2_RETRY_S", "30"))
        # Short prompt additions (Pi tool turns, forced </think>): feed straight through TP2 instead of
        # pulling state back to forge, waking build_sa, and pushing back to TP2 (0 = off).
        self.feed_max = int(os.environ.get("TP2_FEED_MAX", "96"))
        # Runtime slow-ANE guard (Claude 03:40 finding #5): if 64L verify exceeds TP2_SLOW_MS for
        # TP2_SLOW_STREAK consecutive cycles, log a warning and optionally fall back to single-Mac verify.
        self.slow_ms = float(os.environ.get("TP2_SLOW_MS", "115.0"))
        self.slow_streak_lim = int(os.environ.get("TP2_SLOW_STREAK", "3"))
        self.slow_fallback = os.environ.get("TP2_SLOW_FALLBACK", "1") == "1"
        self._slow_streak = 0

        d = eng.drafter
        if d is not None and hasattr(d, "pc") and hasattr(d, "sc"):
            self.pc = lambda t: d.pc[int(t)].float().numpy()
            self.sc = lambda c: d.sc[torch.as_tensor(np.asarray(c, np.int64))].float().numpy()
        else:
            self.pc = self.sc = None

        self.tp2_only = bool(getattr(self.mb, "is_tp2_only", False))
        if self.tp2_only:
            self.cli = self.mb.cli
            self.connected = True
            self.down_until = 0.0
            self.tp2_dirty = False
            self.tp2_kv_ok = 0
            self.mb_dirty = False
            self.mb_kv_ok = 0
            self.req = self._req()
        else:
            self.cli = Tp2Client(self.sock_path, self.ctrl_shm)
            self.connected = False
            self.down_until = 0.0

            # Bidirectional sync bookkeeping between CoreAIQwenBridge (mb) and TP2 workers:
            #   tp2_dirty:   mb has newer GDN / KV state that TP2 has not received yet
            #   tp2_kv_ok:   TP2 KV rows [0, tp2_kv_ok) match mb
            #   mb_dirty:    TP2 has newer decoded GDN / KV state that mb has not received yet
            #   mb_kv_ok:    mb KV rows [0, mb_kv_ok) match TP2
            self.tp2_dirty = True
            self.tp2_kv_ok = 0
            self.mb_dirty = False
            self.mb_kv_ok = 0
            self.req = self._req()

            self._install_state_hooks()
            self._try_connect()

        # Optional minimal C/NEON fast-dispatch library (libtp2_fast_dispatch.dylib, default ON)
        self.fast = None
        if os.environ.get("TP2_FAST_DISPATCH", "1") == "1":
            try:
                from tp2_fast_dispatch import FastDispatch
                self.fast = FastDispatch(self.e.drafter, self.mb.emb, cli=self.cli, log=self.log)
            except Exception as e:  # noqa: BLE001
                self.log(f"tp2: fast C dispatch unavailable ({type(e).__name__}: {e}); using Python dispatch")

        self._install_gpu_draft_hooks()

        self.log(
            f"tp2: BANNER Arch 3A 64L TP2 {'ONLY (prefill+decode)' if self.tp2_only else 'verifier'} "
            f"| sock={self.sock_path} ctrl_shm={self.ctrl_shm} "
            f"| connected={self.connected} T={self.cli.T} dyn_t8={int(getattr(self.cli, 'has_dyn_t8', False))} "
            f"pf64={int(self.cli.has_pf64)} pf4096={int(getattr(self.cli, 'has_pf4096', False))} "
            f"emb_ids={int(getattr(self.cli, 'has_emb_ids', False))} "
            f"draft_head={int(getattr(self.cli, 'has_draft_head', False))} "
            f"gpu_draft={int(self._can_gpu_draft())} "
            f"topk_rdma={int(getattr(self.cli, 'has_topk_rdma', False))} async_cm={int(self.async_commit)} "
            f"draft_gap={1e3 * self.draft_gap:.1f}ms Lmax={self.cli.Lmax} "
            f"| tree={'on' if self.use_tree else 'off'} sampled={'on' if self.allow_sampled else 'off'} "
            f"| fast_c={'on(drafter+samp)' if (self.fast and self.fast.can_drafter) else ('on(samp+emb)' if self.fast else 'off')}"
        )

    def _can_gpu_draft(self) -> bool:
        d = getattr(self.e, "drafter", None)
        return bool(
            self.want_gpu_draft
            and getattr(self.cli, "has_gpu_draft", False)
            and self.fast is not None
            and self.fast.can_drafter
            and d is not None
            and getattr(d, "unrot", None) is None
        )

    def _flush_deferred_commit(self, ingest_taps: bool = True) -> None:
        if self._deferred_commit is None:
            return
        p_prev, path_prev = self._deferred_commit
        self._deferred_commit = None
        if not self.connected:
            return
        if ingest_taps and self._can_gpu_draft() and self._d_ring_gen == self._gpu_ring_gen:
            _, _, _, _, pr = self.cli.draft_step(
                0, int(p_prev) + len(path_prev), commit_p0=p_prev, commit_path=path_prev, ingest_only=True
            )
            self.req["commit_ms"] += pr["cm_ms"]
        else:
            self.req["commit_ms"] += self.cli.commit(p_prev, path_prev)

    def _install_gpu_draft_hooks(self) -> None:
        d = getattr(self.e, "drafter", None)
        if d is not None:
            if hasattr(d, "reset"):
                dr0 = d.reset
                def _d_reset(*a, **k):
                    self._d_ring_gen += 1
                    self._gpu_draft_pos = -1
                    return dr0(*a, **k)
                d.reset = _d_reset
            if hasattr(d, "flush"):
                df0 = d.flush
                def _d_flush(*a, **k):
                    had = len(getattr(d, "pending", ()))
                    res = df0(*a, **k)
                    if had >= int(getattr(d, "R", 8)):
                        self._d_ring_gen += 1
                    return res
                d.flush = _d_flush
        if hasattr(self.e, "_ring_restore"):
            rr0 = self.e._ring_restore
            def _e_ring_restore(*a, **k):
                res = rr0(*a, **k)
                self._d_ring_gen += 1
                self._gpu_draft_pos = -1
                return res
            self.e._ring_restore = _e_ring_restore
        if self.tp2_only:
            mb = self.mb
            if hasattr(mb, "reset"):
                mr0 = mb.reset
                def _mb_reset(*a, **k):
                    self._deferred_commit = None
                    self._gpu_draft_pos = -1
                    self._d_ring_gen += 1
                    return mr0(*a, **k)
                mb.reset = _mb_reset
            if hasattr(mb, "restore"):
                mre0 = mb.restore
                def _mb_restore(*a, **k):
                    self._deferred_commit = None
                    self._gpu_draft_pos = -1
                    self._d_ring_gen += 1
                    return mre0(*a, **k)
                mb.restore = _mb_restore
            if hasattr(mb, "snapshot"):
                msn0 = mb.snapshot
                def _mb_snapshot(*a, **k):
                    self._flush_deferred_commit(ingest_taps=True)
                    return msn0(*a, **k)
                mb.snapshot = _mb_snapshot
            if hasattr(mb, "feed"):
                mf0 = mb.feed
                def _mb_feed(*a, **k):
                    self._flush_deferred_commit(ingest_taps=True)
                    return mf0(*a, **k)
                mb.feed = _mb_feed

    @staticmethod
    def _req():
        return {
            "cycles": 0, "tp2": 0, "fallback": 0, "tree": 0, "chain": 0, "lookup": 0, "sampled": 0,
            "t8": 0, "t16": 0, "spec_hit": 0, "spec_try": 0,
            "tok": 0, "verify_ms": 0.0, "commit_ms": 0.0, "push_n": 0, "push_ms": 0.0,
            "pull_n": 0, "pull_ms": 0.0,
        }

    def _try_connect(self) -> bool:
        if self.connected:
            return True
        if time.time() < self.down_until:
            return False
        try:
            info = self.cli.connect()
            self.connected = True
            self.tp2_dirty = not self.tp2_only
            self.tp2_kv_ok = 0
            self.log(f"tp2: connected to tp2_worker_r0 (T={info['T']}, pf64={int(info.get('has_pf64', False))}, Lmax={info['Lmax']})")
            return True
        except Exception as e:  # noqa: BLE001
            self.down_until = time.time() + self.retry_s
            self.log(f"tp2: connect failed ({type(e).__name__}: {e}); retry in {self.retry_s:.0f}s")
            return False

    def _drop(self, why: str) -> None:
        self._deferred_commit = None
        self._gpu_draft_pos = -1
        self._gpu_ring_gen = -1
        self.cli.close()
        self.connected = False
        self.tp2_dirty = not self.tp2_only
        self.tp2_kv_ok = 0
        self.down_until = time.time() + self.retry_s
        if self.tp2_only:
            self.e.fed = []
            self.mb.pos = 0
            self.mb.hi = 0
            if getattr(self.e, "drafter", None) is not None:
                try:
                    self.e.drafter.reset()
                except Exception:  # noqa: BLE001
                    pass
            self.log(f"tp2_only: worker disconnected ({why}) -> cleared cache; retry in {self.retry_s:.0f}s")
            return
        if self.mb_dirty:
            # Claude 04:40 finding #5: forge's state lived only on TP2; invalidate prompt cache & bridge
            # so a subsequent request cannot treat the stale pre-TP2 bridge state as valid.
            self.mb_dirty = False
            self.mb_kv_ok = 0
            self.e.fed = []
            try:
                self._mb_reset_orig()
            except Exception:  # noqa: BLE001
                pass
            if getattr(self.e, "drafter", None) is not None:
                try:
                    self.e.drafter.reset()
                except Exception:  # noqa: BLE001
                    pass
            self._v8_rewind_orig(0)
            self.log(f"tp2: disconnected ({why}) with mb_dirty=True -> invalidated forge prompt cache; fallback for {self.retry_s:.0f}s")
            return
        self.log(f"tp2: disconnected ({why}); falling back to served verifier for {self.retry_s:.0f}s")

    def _mark_tp2_dirty(self, kv_valid_below: int) -> None:
        self.tp2_dirty = True
        self.tp2_kv_ok = min(self.tp2_kv_ok, int(kv_valid_below))

    def _ensure_mb_synced(self) -> None:
        """Pull TP2's decoded GDN + KV rows back into mb before anything reads mb."""
        self._flush_deferred_commit(ingest_taps=True)
        if self.tp2_only or not self.mb_dirty:
            return
        if not self.connected:
            raise RuntimeError("tp2: worker disconnected while mb_dirty=True (decoded state lost)")
        mb = self.mb
        r0, r1 = int(self.mb_kv_ok), int(mb.pos)
        if r1 > r0:
            mb.fit(r1)
        g_ms, k_ms = pull_state_to_bridge(self.cli, mb, r0, r1)
        self.mb_dirty = False
        self.mb_kv_ok = r1
        self.req["pull_n"] += 1
        self.req["pull_ms"] += g_ms + k_ms
        # Inform V8's K8V16 fp16 V shadow copy that rows >= r0 changed in mb.kv
        v8 = getattr(self.e, "v8", None)
        if v8 is not None and hasattr(v8, "rewind"):
            self._v8_rewind_orig(r0)

    def _ensure_tp2_synced(self) -> None:
        """Push mb's GDN + new KV rows [tp2_kv_ok, mb.pos) into TP2 before decode verify."""
        if self.tp2_only or not self.tp2_dirty:
            return
        mb = self.mb
        r0, r1 = int(self.tp2_kv_ok), int(mb.pos)
        if r1 == 0 and int(getattr(mb, "pending", 0)) == 0:
            # Cold start: all GDN states are zero and 0 KV rows to push -> 0.2 ms RESET instead of 40 MB push!
            self.cli.reset(scrub_kv=False)
            self.tp2_dirty = False
            self.tp2_kv_ok = 0
            self.mb_kv_ok = 0
            return
        g_ms, k_ms = push_state_from_bridge(self.cli, mb, r0, r1)
        self.tp2_dirty = False
        self.tp2_kv_ok = r1
        self.mb_kv_ok = r1
        self.req["push_n"] += 1
        self.req["push_ms"] += g_ms + k_ms

    def _install_state_hooks(self) -> None:
        mb, eng = self.mb, self.e
        r0, rs0, sn0 = mb.restore, mb.reset, mb.snapshot
        self._mb_reset_orig = rs0
        call0 = mb.call
        pb0 = getattr(mb, "prefill_block", None)

        def restore(snap, *a, **k):
            self.mb_dirty = False
            self._mark_tp2_dirty(0 if "kv" in snap else int(snap["pos"]))
            res = r0(snap, *a, **k)
            self.mb_kv_ok = int(mb.pos)
            return res

        def reset(*a, **k):
            self.mb_dirty = False
            self._mark_tp2_dirty(0)
            self.mb_kv_ok = 0
            return rs0(*a, **k)

        def snapshot(*a, **k):
            self._ensure_mb_synced()
            return sn0(*a, **k)

        def call(*a, **k):
            self._ensure_mb_synced()
            p_before = int(mb.pos)
            res = call0(*a, **k)
            self._mark_tp2_dirty(p_before)
            return res

        mb.restore, mb.reset, mb.snapshot, mb.call = restore, reset, snapshot, call
        if pb0 is not None:
            def prefill_block(*a, **k):
                self._ensure_mb_synced()
                p_before = int(mb.pos)
                res = pb0(*a, **k)
                self._mark_tp2_dirty(p_before)
                return res
            mb.prefill_block = prefill_block

        f0 = eng._feed

        def _feed(ids, ingest=None, logits=True):
            n_ids = len(ids)
            # Short prompt continuations (e.g. Pi tool turns 13..96 tok, forced </think>): run straight on TP2
            # without pulling state to forge, waking build_sa, or pushing back to TP2!
            if (
                n_ids > 0
                and self.feed_max > 0
                and n_ids <= self.feed_max
                and (self.mb_dirty or n_ids <= 32)
                and self._try_connect()
                and int(mb.pos) + n_ids + self.cli.T <= self.cli.Lmax
                and mb.fit(int(mb.pos) + n_ids + self.cli.T)
            ):
                return self._feed_on_tp2(ids, ingest=ingest, logits=logits)
            self._ensure_mb_synced()
            p_before = int(mb.pos)
            res = f0(ids, ingest, **({"logits": logits} if "logits" in getattr(f0, "__code__", type("", (), {"co_varnames": ()})).co_varnames else {}))
            self._mark_tp2_dirty(p_before)
            return res

        eng._feed = _feed

        fb0 = getattr(eng, "_feed_blocks", None)
        if fb0 is not None:
            def _feed_blocks(*a, **k):
                self._ensure_mb_synced()
                p_before = int(mb.pos)
                res = fb0(*a, **k)
                self._mark_tp2_dirty(p_before)
                return res
            eng._feed_blocks = _feed_blocks

        v8 = getattr(eng, "v8", None)
        self._v8_rewind_orig = v8.rewind if (v8 is not None and hasattr(v8, "rewind")) else (lambda pos: None)
        if v8 is not None:
            if hasattr(v8, "rewind"):
                rw0 = v8.rewind
                def rewind(pos, *a, **k):
                    self._mark_tp2_dirty(int(pos))
                    return rw0(pos, *a, **k)
                v8.rewind = rewind
            if hasattr(v8, "sync_from_bridge"):
                sb0 = v8.sync_from_bridge
                def sync_from_bridge(*a, **k):
                    self._ensure_mb_synced()
                    return sb0(*a, **k)
                v8.sync_from_bridge = sync_from_bridge
            if hasattr(v8, "run"):
                run0 = v8.run
                def v8_run(ids, p0, *a, **k):
                    self._ensure_mb_synced()
                    res = run0(ids, p0, *a, **k)
                    self._mark_tp2_dirty(int(p0))
                    return res
                v8.run = v8_run

    def _feed_on_tp2(self, ids, ingest=None, logits=True):
        """Feed a short continuation (1..feed_max tokens) directly through TP2 in T-sized chain chunks.

        Avoids pulling state to forge, waking build_sa ANE, and pushing state back to TP2.
        Feeds exact DFlash2 tap features to `ingest` / `eng.drafter.add_context` and returns the
        last token's full (248,320,) fp16 logits when logits=True.
        """
        mb, eng = self.mb, self.e
        T = 8 if getattr(self.cli, "has_dyn_t8", False) else self.cli.T
        parent = np.arange(-1, T - 1, dtype=np.int64)
        depth = np.arange(T, dtype=np.int64)
        on_f = ingest if ingest is not None else (eng.drafter.add_context if eng.drafter is not None else None)
        want_fn = getattr(on_f, "wants", lambda a_, n_: True) if on_f is not None else (lambda a_, n_: False)
        t0 = time.perf_counter()
        self._flush_deferred_commit(ingest_taps=True)
        self._ensure_tp2_synced()
        out_logits = None
        i = 0
        ncalls = 0
        n_tot = len(ids)
        try:
            while i < n_tot:
                chunk = [int(x) for x in ids[i : i + T]]
                n = len(chunk)
                pad = chunk + [chunk[-1]] * (T - n)
                p = int(mb.pos)
                is_last = (i + n >= n_tot)
                out = self.cli.verify(p, parent, depth, mb.emb[pad].T, want_logits=bool(logits and is_last), T_override=T)
                self.cli.commit(p, list(range(n)))
                if on_f is not None and want_fn(p, n):
                    feats = np.array(out["taps"][:n], dtype=np.float16, copy=True)
                    on_f(feats, np.arange(p, p + n))
                if logits and is_last:
                    out_logits = np.array(out["logits"][n - 1], dtype=np.float16, copy=True)
                mb.pos = p + n
                mb.hi = max(int(mb.hi), mb.pos)
                mb.pending = 0
                self.tp2_kv_ok = mb.pos
                self.mb_dirty = True
                i += n
                ncalls += 1
        except Exception as e:  # noqa: BLE001
            self._drop(f"feed_on_tp2: {type(e).__name__}: {str(e)[:120]}")
            raise
        dt_ms = 1e3 * (time.perf_counter() - t0)
        self.log(f"tp2: short feed {n_tot} tok directly on TP2 in {dt_ms:.0f} ms ({ncalls} calls, pos -> {mb.pos})")
        return out_logits

    def cycle(self, eng, anchor, samp, rng, seen, hist, dry, orig):
        """Replacement for eng.draft_cycle / tree.cycle."""
        import qwen38_server as S

        mb, d = self.mb, eng.drafter
        temp, top_p, top_k, presence = samp
        self.req["cycles"] += 1

        if (temp > 0 and not self.allow_sampled) or not self._try_connect():
            self._ensure_mb_synced()
            self.req["fallback"] += 1
            return orig(anchor, samp, rng, seen, hist, dry)

        T = self.cli.T
        p = int(mb.pos)
        if p + T > self.cli.Lmax or not mb.fit(p + T):
            self._ensure_mb_synced()
            self.req["fallback"] += 1
            return orig(anchor, samp, rng, seen, hist, dry)

        t0 = time.perf_counter()
        lazy = hasattr(d, "flush")

        # 1. Propose drafts (prompt lookup or DFlash2 tree/chain)
        lookup_drafts = None
        if eng.ngram is not None and eng.tokens is not None and lazy:
            lookup_drafts = eng.ngram.propose(eng.tokens, anchor)

        source = "dflash"
        dyn_t8 = bool(T == 16 and getattr(self.cli, "has_dyn_t8", False))
        use_gd = self._can_gpu_draft()
        T_run = T
        if lookup_drafts is not None:
            self._spec_pos = -1
            self._spec_map = {}
            source = "lookup"
            if use_gd and self._deferred_commit is not None:
                self._flush_deferred_commit(ingest_taps=True)
            if (not use_gd) and len(d.pending) >= d.R + d.RP:
                d.flush()
            if dyn_t8 and len(lookup_drafts) <= 7:
                T_run = 8
            tok = [int(anchor)] + [int(t) for t in lookup_drafts[: T_run - 1]]
            while len(tok) < T_run:
                tok.append(tok[-1])
            parent = np.arange(-1, T_run - 1, dtype=np.int64)
            depth = np.arange(T_run, dtype=np.int64)
            tok = np.array(tok, dtype=np.int64)
            is_tree_cyc = False
            self.req["lookup"] += 1
        elif use_gd:
            self._spec_pos = -1
            self._spec_map = {}
            try:
                if self._d_ring_gen != self._gpu_ring_gen or self._gpu_draft_pos != p:
                    if self._d_ring_gen != self._gpu_ring_gen:
                        self._flush_deferred_commit(ingest_taps=False)
                        if lazy:
                            d.flush()
                        self.cli.draft_sync_ring(d.ring, d.slot_pos)
                        self._gpu_ring_gen = self._d_ring_gen
                    else:
                        self._flush_deferred_commit(ingest_taps=True)
                    xfer_rows = list(d.pending) if lazy else []
                    if lazy:
                        d.pending = []
                    while len(xfer_rows) > 8:
                        self.cli.draft_step(0, p, xfer_rows=xfer_rows[:8], ingest_only=True)
                        xfer_rows = xfer_rows[8:]
                    ids_tk, vals_tk, r_out, hp_out, dprof = self.cli.draft_step(
                        int(anchor), p, anchor_emb=mb.emb[anchor], xfer_rows=xfer_rows, top_k=16
                    )
                else:
                    cm = self._deferred_commit
                    self._deferred_commit = None
                    ids_tk, vals_tk, r_out, hp_out, dprof = self.cli.draft_step(
                        int(anchor),
                        p,
                        anchor_emb=mb.emb[anchor],
                        commit_p0=cm[0] if cm is not None else 0,
                        commit_path=cm[1] if cm is not None else None,
                        top_k=16,
                    )
                    self.req["commit_ms"] += dprof["cm_ms"]
            except Exception as e:  # noqa: BLE001
                self._drop(f"gpu_draft: {type(e).__name__}: {str(e)[:120]}")
                raise
            _tt0 = time.perf_counter() if self._gd_prof else 0.0
            parent, tok, depth, is_tree_cyc = self.fast.build_tree_from_gpu_draft(
                int(anchor), ids_tk, vals_tk, r_out, hp_out, T - 1, self.topc, self.tau, top_k=16, use_tree=self.use_tree
            )
            if self._gd_prof:
                _tt_ms = 1e3 * (time.perf_counter() - _tt0)
                self._gd_prof_sum[0] += dprof["gpu_ms"]
                self._gd_prof_sum[1] += dprof["head_ms"]
                self._gd_prof_sum[2] += dprof["cm_ms"]
                self._gd_prof_sum[3] += _tt_ms
                self._gd_prof_sum[4] += dprof["tot_ms"] + _tt_ms
                self._gd_prof_cnt += 1
                if (self._gd_prof_cnt & 15) == 0:
                    c_ = float(self._gd_prof_cnt)
                    s_ = self._gd_prof_sum
                    self.log(
                        f"GPU_DRAFT_PROF({self._gd_prof_cnt}): gpu={s_[0]/c_:.2f} head={s_[1]/c_:.2f} "
                        f"cm_wait={s_[2]/c_:.2f} tree={s_[3]/c_:.2f} tot={s_[4]/c_:.2f} ms"
                    )
            if (
                self.gpu_extend16
                and T >= 16
                and int(p) < self.gpu_extend_max_pos
                and len(depth) >= 8
                and int(depth[7]) == 7
                and (float(self.fast._out_is_chain[1]) * 1e-4) >= self.gpu_extend_prob
            ):
                anc2 = int(tok[7])
                ids2, vals2, r2, hp2, _ = self.cli.draft_step(
                    anc2, p + 7, anchor_emb=mb.emb[anc2], top_k=16
                )
                p2, t2, d2, is_tr2 = self.fast.build_tree_from_gpu_draft(
                    anc2, ids2, vals2, r2, hp2, 8, self.topc, self.tau, top_k=16, use_tree=self.use_tree
                )
                ext_parent = np.empty(16, dtype=np.int32)
                ext_tok = np.empty(16, dtype=np.int64)
                ext_depth = np.empty(16, dtype=np.int32)
                ext_parent[:8] = parent[:8]
                ext_tok[:8] = tok[:8]
                ext_depth[:8] = depth[:8]
                for j_ in range(8):
                    sp_ = int(p2[1 + j_])
                    ext_parent[8 + j_] = 7 if sp_ == 0 else (7 + sp_)
                    ext_tok[8 + j_] = int(t2[1 + j_])
                    ext_depth[8 + j_] = 7 + int(d2[1 + j_])
                parent, tok, depth, is_tree_cyc = ext_parent, ext_tok, ext_depth, is_tr2
            if dyn_t8:
                is_ext16 = bool(len(depth) > 8 and int(np.max(depth)) > 7)
                if (not is_ext16) and ((not self.use_tree) or (len(depth) >= 8 and int(np.max(depth[:8])) >= self.dyn_min_depth)):
                    T_run = 8
                    tok = tok[:8]
                    parent = parent[:8]
                    depth = depth[:8]
                    is_tree_cyc = not all(int(parent[r_]) == r_ - 1 for r_ in range(1, 8))
        elif self.spec_draft > 0 and p == self._spec_pos and int(anchor) in self._spec_map:
            parent, tok, depth, is_tree_cyc, p7_c = self._spec_map[int(anchor)]
            if self.fast is not None:
                self.fast._out_is_chain[1] = p7_c
            self._spec_pos = -1
            self._spec_map = {}
            self.req["spec_hit"] += 1
            if dyn_t8 and ((not self.use_tree) or (len(depth) >= 8 and int(np.max(depth[:8])) >= self.dyn_min_depth)):
                T_run = 8
                tok = tok[:8]
                parent = parent[:8]
                depth = depth[:8]
                is_tree_cyc = not all(int(parent[r_]) == r_ - 1 for r_ in range(1, 8))
        else:
            self._spec_pos = -1
            self._spec_map = {}
            if self.draft_gap > 0.0:
                now = time.perf_counter()
                if now < eng.verify_end + self.draft_gap:
                    time.sleep(eng.verify_end + self.draft_gap - now)
            if self.fast is not None and self.fast.can_drafter:
                parent, tok, depth, is_tree_cyc = self.fast.propose_and_build_tree(
                    anchor, p, T - 1, self.topc, self.tau, top_k=16, use_tree=self.use_tree
                )
            else:
                path0, info = d.propose(anchor, p)
                drafts = [int(t) for t in path0]
                if self.use_tree and self.pc is not None and info is not None and hasattr(info, "_make_logits"):
                    f = info._make_logits
                    cl = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
                    raw, rr = cl["raw"], cl.get("r")
                    cand = info["cand"].numpy()
                    unary = np.take_along_axis(raw, cand, 1).astype(np.float32) * (
                        1.0 if rr is None else np.asarray(rr, np.float32)[:, None]
                    )
                    hp = info["hp"].numpy().astype(np.float32)
                    parent, tok, depth, _, ctok, _ = self.TV.build_tree(
                        anchor, cand, unary, hp, self.pc, self.sc, n=T - 1, topc=self.topc, tau=self.tau
                    )
                    is_tree_cyc = not self.TV.is_chain(parent, tok, ctok)
                else:
                    tok = [int(anchor)] + drafts[: T - 1]
                    while len(tok) < T:
                        tok.append(tok[-1])
                    parent = np.arange(-1, T - 1, dtype=np.int64)
                    depth = np.arange(T, dtype=np.int64)
                    tok = np.array(tok, dtype=np.int64)
                    is_tree_cyc = False
            # Dynamic T=8 / T=16 per-cycle dispatch:
            # Best-first tree adds nodes in strictly descending probability order. If the top-8 nodes reach
            # depth >= dyn_min_depth (default 7 = pure chain 0->1->...->7, no branch beat token 7!), run fast T=8;
            # otherwise the drafter is uncertain & branching -> run full 16-node tree verify (T=16)!
            if dyn_t8:
                is_ext16 = bool(len(depth) > 8 and int(np.max(depth)) > 7)
                if (not is_ext16) and ((not self.use_tree) or (len(depth) >= 8 and int(np.max(depth[:8])) >= self.dyn_min_depth)):
                    T_run = 8
                    tok = tok[:8]
                    parent = parent[:8]
                    depth = depth[:8]
                    is_tree_cyc = not all(int(parent[r_]) == r_ - 1 for r_ in range(1, 8))

        # 2. Handover state if needed + run 64L TP2 verify
        t1 = time.perf_counter()
        use_rdma_topk = bool(
            temp > 0
            and self.use_topk_rdma
            and getattr(self.cli, "has_topk_rdma", False)
            and self.fast is not None
            and top_k
            and 0 < int(top_k) <= 1024
        )
        try:
            if getattr(self.cli, "_pending_commit", False):
                self.req["commit_ms"] += self.cli.wait_commit()
            self._ensure_tp2_synced()
            want_lg = bool(temp > 0 and not use_rdma_topk)
            want_tk = int(top_k) if use_rdma_topk else 0
            do_spec = bool(
                self.spec_draft > 0
                and temp == 0
                and T_run == 8
                and len(depth) >= 8
                and int(depth[7]) == 7
                and self.fast is not None
                and self.fast.can_prep
                and (float(self.fast._out_is_chain[1]) * 1e-4) >= self.spec_prob
            )
            if (not do_spec) and getattr(self.cli, "has_emb_ids", False):
                out = self.cli.verify(
                    p, parent, depth, None, want_logits=want_lg, want_topk=want_tk, T_override=T_run, tok_ids=tok
                )
            elif self.fast is not None and self.cli.emb is not None and self.fast.gather_emb_into(tok, self.cli.emb, T_run):
                if do_spec:
                    meta = self.cli.verify_async(p, parent, depth, None, want_logits=want_lg, want_topk=want_tk, T_override=T_run)
                    self._spec_map = self.fast.spec_predraft_local(
                        int(tok[7]), p + 7, T - 1, self.topc, self.tau,
                        top_k=16, use_tree=self.use_tree, mode=self.spec_draft, n_cands=self.spec_cands,
                    )
                    self._spec_pos = p + 8 if self._spec_map else -1
                    self.req["spec_try"] += 1
                    out = self.cli.verify_wait(meta)
                else:
                    out = self.cli.verify(p, parent, depth, None, want_logits=want_lg, want_topk=want_tk, T_override=T_run)
            else:
                out = self.cli.verify(p, parent, depth, mb.emb[tok].T, want_logits=want_lg, want_topk=want_tk, T_override=T_run)
        except Exception as e:  # noqa: BLE001
            was_dirty = self.mb_dirty
            self._drop(f"verify: {type(e).__name__}: {str(e)[:120]}")
            if not was_dirty and not self.tp2_only:
                self.req["fallback"] += 1
                return orig(anchor, samp, rng, seen, hist, dry)
            raise

        t2 = eng.verify_end = time.perf_counter()

        # 3. Accept walk (greedy fast-path uses global argmax directly; sampled uses RDMA top-K or full logits)
        kids: dict[int, dict[int, int]] = {}
        for r_ in range(1, len(tok)):
            kids.setdefault(int(parent[r_]), {})[int(tok[r_])] = r_

        if temp > 0:
            lg = out["logits"]
            tk_ids, tk_vals = out.get("topk_ids"), out.get("topk_vals")
            fast_s = self.fast
            min_p = float(getattr(eng, "min_p", 0.0))
            breakers = getattr(eng, "breakers", frozenset())

            def row_dist(v_, toks_):
                h_ = None if hist is None else hist + toks_
                if tk_ids is not None and tk_vals is not None and fast_s is not None:
                    return fast_s.sample_dist_topk(
                        tk_ids[v_], tk_vals[v_], temp, top_p, seen, presence, h_, dry, min_p, breakers, S.dry_matches
                    )
                if fast_s is not None and top_k and 0 < top_k <= 1024:
                    r_ = fast_s.sample_dist(lg[v_], temp, top_p, top_k, seen, presence, h_, dry, min_p, breakers, S.dry_matches)
                    if r_ is not None:
                        return r_
                return eng.dist(lg[v_], temp, top_p, top_k, seen, presence, h_, dry)

            def on_accept(t_):
                seen[t_] = 1.0

            path, nxt, _ = self.TV.walk_sampled(row_dist, kids, rng, eng.stops, on_accept)
            self.req["sampled"] += 1
        else:
            am = out["argmax"]
            v, path, nxt = 0, [0], None
            while True:
                a = int(am[v])
                c = kids.get(v, {}).get(a)
                if c is None or a in eng.stops:
                    nxt = a
                    break
                seen[a] = 1.0
                path.append(c)
                v = c

        k1 = len(path)
        k = k1 - 1
        t3 = time.perf_counter()

        # 4. Copy DFlash2 taps, then launch commit (or defer into next cycle's fused GPU draft_step!)
        if use_gd:
            self._deferred_commit = (p, path)
            self._gpu_draft_pos = p + k1
            cm_ms = 0.0
        else:
            feats = np.array(out["taps"][path], dtype=np.float16, copy=True)
            try:
                if self.async_commit and hasattr(self.cli, "commit_async"):
                    self.cli.commit_async(p, path)
                    cm_ms = 0.0
                else:
                    cm_ms = self.cli.commit(p, path)
            except Exception as e:  # noqa: BLE001
                self._drop(f"commit: {type(e).__name__}: {str(e)[:120]}")
                raise

            if lazy:
                d.add_context(feats, np.arange(p, p + k1), flush=False)
            else:
                d.add_context(feats, np.arange(p, p + k1))

        # Advance bridge position bookkeeping; mark mb dirty (side-by-side mode only)
        mb.pos = p + k1
        mb.hi = max(int(mb.hi), mb.pos)
        mb.pending = 0
        if not self.tp2_only:
            self.tp2_kv_ok = mb.pos
            self.mb_dirty = True

        t4 = time.perf_counter()
        for key, dt in (("draft", t1 - t0), ("verify", t2 - t1), ("sample", t3 - t2), ("ctx", t4 - t3)):
            eng.tm[key] += dt
        eng.cycles += 1
        eng.acc_hist[min(k, 7)] += 1
        if source == "lookup":
            eng.ngram.update(min(k, 7))

        q = self.req
        q["tp2"] += 1
        q["tree" if is_tree_cyc else "chain"] += 1
        q["t16" if T_run == 16 else "t8"] += 1
        q["tok"] += k1
        q["verify_ms"] += out["ms_total"]
        q["commit_ms"] += cm_ms

        # Slow-ANE guard (Claude 03:40 finding #5)
        if self.slow_ms > 0 and out["ms_layers"] > self.slow_ms:
            self._slow_streak += 1
            if self._slow_streak >= self.slow_streak_lim:
                self.log(
                    f"tp2: WARNING slow-ANE state detected ({out['ms_layers']:.1f} ms > {self.slow_ms:.1f} ms "
                    f"for {self._slow_streak} cycles)"
                )
                if self.slow_fallback and not self.tp2_only:
                    self._ensure_mb_synced()
                    self._drop(f"slow-ANE state ({out['ms_layers']:.1f} ms)")
                    self._slow_streak = 0
        else:
            self._slow_streak = 0

        committed = [int(anchor)] + [int(tok[r_]) for r_ in path[1:]]
        return [int(tok[r_]) for r_ in path[1:]] + [int(nxt)], committed

    def request_end(self) -> None:
        self._spec_pos = -1
        self._spec_map = {}
        if self.connected and self._deferred_commit is not None:
            try:
                self._flush_deferred_commit(ingest_taps=True)
            except Exception as e:  # noqa: BLE001
                self._drop(f"commit(end_gd): {type(e).__name__}: {str(e)[:120]}")
        if self.connected and getattr(self.cli, "_pending_commit", False):
            try:
                self.req["commit_ms"] += self.cli.wait_commit()
            except Exception as e:  # noqa: BLE001
                self._drop(f"commit(end): {type(e).__name__}: {str(e)[:120]}")
        q = self.req
        if q["cycles"]:
            n = max(1, q["tp2"])
            self.log(
                f"tp2: {q['cycles']} cycles ({q['tp2']} tp2 [tree {q['tree']}, chain {q['chain']}, lookup {q['lookup']}, "
                f"t8 {q['t8']}, t16 {q['t16']}, spec {q['spec_hit']}/{q['spec_try']}, sampled {q['sampled']}], {q['fallback']} fallback) | {q['tok'] / n:.2f} tok/verify "
                f"| verify {q['verify_ms'] / n:.1f} ms, commit {q['commit_ms'] / n:.2f} ms "
                f"| push {q['push_n']}x ({q['push_ms']:.0f} ms), pull {q['pull_n']}x ({q['pull_ms']:.0f} ms)"
            )
        self.req = self._req()


def install(eng, log=print) -> Tp2Verifier:
    V = Tp2Verifier(eng, log)
    if getattr(eng, "tree", None) is not None:
        t = eng.tree
        orig_tree_cycle = t.cycle
        t.cycle = lambda eng_, anchor, samp, rng, seen, hist, dry, orig_: V.cycle(
            eng_, anchor, samp, rng, seen, hist, dry,
            lambda a, s, r, se, h, dr: orig_tree_cycle(eng_, a, s, r, se, h, dr, orig_),
        )
    else:
        orig_dc = eng.draft_cycle

        def draft_cycle(anchor, samp, rng, seen, hist=None, dry=None):
            new, committed = V.cycle(eng, anchor, samp, rng, seen, hist, dry, orig_dc)
            return eng._dc_tail(new, committed) if hasattr(eng, "_dc_tail") else (new, committed)

        eng.draft_cycle = draft_cycle

    gen0 = eng.generate

    def generate(*a, **k):
        try:
            return gen0(*a, **k)
        finally:
            V.request_end()

    eng.generate = generate
    eng.tp2 = V
    return V
