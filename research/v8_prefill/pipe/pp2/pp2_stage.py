"""PP2 (25 Nov 2026, branch RDMA): the served V8 prefill schedule (v8_engine.V8Prefill.run: every FFN on the ANE through
the build's ffn2 entries, every mixer on the GPU engine, 8 streams of 64-token blocks as 4 pairs) over a LAYER RANGE
[L0, L1), so two Macs can split the 64 layers: stage A = layers 0..31 (m6), stage B = 32..63 (m6b).

Per layer and block the work is exactly the served engine's (same entries, same GPU calls, same order per layer), so
stage A followed by stage B must give the unsplit result bit for bit. Differences from V8Prefill:
  * a process loads only the packages of its layers (StageModel) and its own INT8 KV segments for its attention layers
    (no CoreAIQwenBridge, no decode entries bound);
  * input of a block: embedding rows (L0 == 0) or src(k) -> the [64, 5120] fp16 residual after layer L0 - 1 (blocks
    until it arrives); a feeder thread fills a free stream so the network wait never holds the schedule lock;
  * output: sink(k, h [64, 5120]) after layer L1 - 1 for every block (stage A sends it on), the last token's hidden
    after layer 63 when L1 == 64, the tap features of the tap layers inside the range;
  * after the run: the KV rows [p0, p0 + n) of its attention layers and the DeltaNet states of its DeltaNet layers, as
    host arrays (for the handback to the decoding Mac).
No snapshots (snap_at), no attention projections on the ANE (served: off), cold or continued runs with p0 % 128 == 0.
"""
import ctypes as C_
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

NL, TP, H = 64, 64, 5120


def filter_gpu_manifest(src, layers, out_path, tables_dir=None, hwx_paths=None):
    """The GPU table manifest (manifest_best.json) cut to `layers`: only their layer records and the HWX files they
    reference (indices remapped). tables_dir replaces 'dir' (tables copied to another Mac); hwx_paths maps an HWX
    index of the source manifest to a local path (another Mac's aned cache), else the path is kept."""
    m = json.loads(Path(src).read_text())
    keep = [L for L in m["layers"] if L["i"] in set(layers)]
    used = sorted({mm["hwx"] for L in keep for mm in L["mats"].values()})
    remap = {old: new for new, old in enumerate(used)}
    for L in keep:
        for mm in L["mats"].values():
            mm["hwx"] = remap[mm["hwx"]]
    hw = []
    for old in used:
        h = dict(m["hwx"][old])
        if hwx_paths and old in hwx_paths:
            h["path"] = str(hwx_paths[old])
        hw.append(h)
    m["layers"], m["hwx"] = keep, hw
    if tables_dir is not None:
        m["dir"] = str(tables_dir)
    Path(out_path).write_text(json.dumps(m))
    return Path(out_path), used


def schedule(eng, LR, n, p0, fill, sink=None, taps=(), want=None, snap_at=(), gdn=(), keep_taps=True):
    """The V8 prefill schedule (v8_engine.V8Prefill.run) over the consecutive layers LR for positions [p0, p0 + n)
    (p0 % 128 == 0; the span padded to whole 128-row pairs). eng: g (GPU engine), xa / xb (stream buffers: GPU out ->
    ANE in / ANE out -> GPU in), wa / wb (their GPU handles), UNITS (stream pairs), uplans[ui][L] (ANE pair plans),
    NS, inflight.
      fill(k)        -> [64, 5120] fp16 input residual of 64-row block k (may block: a feeder thread calls it)
      sink(k, h)     every block's residual after LR[-1] (must not block)
      taps / want(k) tap layers inside LR / whether block k's features are wanted (default all real blocks)
      snap_at, gdn   positions (multiples of 128 inside the span) where the DeltaNet state of every layer of `gdn`
                     (inside LR) is captured as its pair ending there completes (V8Prefill's snapshot rule)
    Returns seconds, ane_busy_s, wait_in_s, feats {k: {L: [m, 5120] or sha1}}, last_h (LR[-1] == 63), caps
    {pos: {L: (conv [3, 10240], rec [48, 128, 128])}}."""
    g = eng.g
    L0, L1 = LR[0], LR[-1] + 1
    n_pad = -(-n // (2 * TP)) * 2 * TP
    nv_last = n - (n_pad - 2 * TP)
    nb = n_pad // TP
    kl, cl = (n - 1) // TP, (n - 1) % TP
    want = want or (lambda k: True)
    last, feats = {}, {}
    snap_blk = {}
    for sp in snap_at:
        assert (sp - p0) % (2 * TP) == 0 and p0 < sp < p0 + n, (sp, p0, n)
        snap_blk[(sp - p0) // TP] = sp
    caps = {sp: {} for sp in snap_at}
    gdn_set = {L for L in gdn if L0 <= L < L1}
    NS = min(eng.NS, nb)
    UNITS = eng.UNITS[:NS // 2]
    cv = threading.Condition()
    gcount = {L: 0 for L in LR}
    cur, nxt = list(range(NS)), [None] * NS
    aq = [[] for _ in UNITS]
    err, left = [], [nb]
    gq, ninfl = [], [0]
    feedq = []
    busy = {"ane": 0.0, "wait_in": 0.0}

    def start(s, k):   # under cv: block k goes to stream s once the feeder filled it
        cur[s] = k
        nxt[s] = None
        feedq.append((s, k))
        cv.notify_all()

    with cv:
        for s in range(NS):
            start(s, s)

    def stop(e):
        err.append(e)
        with cv:
            left[0] = 0
            cv.notify_all()

    def feeder():
        try:
            while True:
                with cv:
                    while not feedq and left[0] > 0:
                        cv.wait()
                    if not feedq:
                        return
                    s, k = feedq.pop(0)
                tw = time.perf_counter()
                h = fill(k)
                busy["wait_in"] += time.perf_counter() - tw
                eng.xb[s].np[0, :, 0, :] = h.T
                with cv:
                    nxt[s] = L0
                    cv.notify_all()
        except Exception as e:  # noqa: BLE001
            stop(e)

    def submitter():
        try:
            while True:
                with cv:
                    while True:
                        if left[0] == 0:
                            gq.append(None)
                            cv.notify_all()
                            return
                        ready = [u for u in UNITS if all(cur[s] is not None and nxt[s] is not None for s in u)
                                 and len({nxt[s] for s in u}) == 1 and gcount[nxt[u[0]]] == cur[u[0]]
                                 and not (cur[u[0]] in snap_blk and nxt[u[0]] in gdn_set
                                          and nxt[u[0]] not in caps[snap_blk[cur[u[0]]]])]
                        if ready and ninfl[0] < eng.inflight:
                            u = min(ready, key=lambda u_: (cur[u_[0]], nxt[u_[0]]))
                            L, k = nxt[u[0]], cur[u[0]]
                            for s in u:
                                nxt[s] = None
                            gcount[L] = k + len(u)
                            ninfl[0] += 1
                            break
                        cv.wait()
                pos = p0 + k * TP
                if k == nb - 2 and nv_last < 2 * TP:
                    t = g.v8_submit_pair_nv(L, eng.wb[u[0]], eng.wb[u[1]], eng.wa[u[0]], eng.wa[u[1]], pos, nv_last)
                else:
                    t = g.v8_submit_pair(L, eng.wb[u[0]], eng.wb[u[1]], eng.wa[u[0]], eng.wa[u[1]], pos)
                if t < 0:
                    raise RuntimeError(f"v8_submit {L} failed {t}")
                with cv:
                    gq.append((t, u, L, k))
                    cv.notify_all()
        except Exception as e:  # noqa: BLE001
            stop(e)

    def waiter():
        ts = (C_.c_double * 2)()
        try:
            while True:
                with cv:
                    while not gq:
                        cv.wait()
                    j = gq.pop(0)
                if j is None:
                    return
                t, u, L, kk = j
                if g.v8_wait2(t, ts) < 0:
                    raise RuntimeError(f"v8_wait {L} failed")
                if L in gdn_set and kk + 2 in snap_blk:   # this layer's state at a snapshot position: copy it now
                    cb_, rb_ = np.empty((3, 10240), np.float16), np.empty((48, 128, 128), np.float16)
                    assert g.v8_state(L, cb_.ctypes.data, rb_.ctypes.data) == 0
                    with cv:
                        caps[snap_blk[kk + 2]][L] = (cb_, rb_)
                with cv:
                    ninfl[0] -= 1
                    aq[UNITS.index(u)].append(L)
                    cv.notify_all()
        except Exception as e:  # noqa: BLE001
            stop(e)

    def ane(ui):
        u = UNITS[ui]
        try:
            while True:
                with cv:
                    while not aq[ui] and left[0] > 0:
                        cv.wait()
                    if left[0] == 0 and not aq[ui]:
                        return
                    L = aq[ui].pop(0)
                ta = time.perf_counter()
                eng.uplans[ui][L].run()
                busy["ane"] += time.perf_counter() - ta
                if L in taps:
                    for s in u:
                        if cur[s] * TP < n and want(cur[s]):
                            m_ = min(TP, n - cur[s] * TP)
                            f_ = np.array(eng.xb[s].np[0, :, 0, :m_], np.float16).T.copy()
                            feats.setdefault(cur[s], {})[L] = f_ if keep_taps else hashlib.sha1(f_).hexdigest()
                if L == L1 - 1:
                    for s in u:
                        if sink is not None:
                            sink(cur[s], np.array(eng.xb[s].np[0, :, 0, :], np.float16).T.copy())
                        if L1 == NL and cur[s] == kl:
                            last["h"] = np.array(eng.xb[s].np[0, :, 0, cl], np.float16)
                if L + 1 < L1:
                    with cv:
                        for s in u:
                            nxt[s] = L + 1
                        cv.notify_all()
                    continue
                with cv:
                    for s in u:
                        left[0] -= 1
                        if cur[s] + NS < nb:
                            start(s, cur[s] + NS)
                        else:
                            cur[s] = None
                    cv.notify_all()
        except Exception as e:  # noqa: BLE001
            stop(e)

    th = [threading.Thread(target=feeder, daemon=True), threading.Thread(target=submitter, daemon=True),
          threading.Thread(target=waiter, daemon=True)] + \
         [threading.Thread(target=ane, args=(ui,), daemon=True) for ui in range(len(UNITS))]
    t0 = time.perf_counter()
    for x in th:
        x.start()
    for x in th:
        x.join()
    if err:
        raise err[0]
    return {"seconds": time.perf_counter() - t0, "ane_busy_s": busy["ane"], "wait_in_s": busy["wait_in"],
            "feats": {k: feats[k] for k in sorted(feats) if all(L in feats[k] for L in taps)},
            "last_h": last.get("h"), "caps": caps}


def write_kv_rows(kv_dict, starts, r0, rows):
    """KV rows {L: (k [4, 256, m], v [4, m, 256], ks [4, m], vs [4, m])} -> positions [r0, r0 + m) of segment buffers
    kv_dict[L] = [(k_np [4, 256, R], v_np [4, R, 256], ks_np [4, R], vs_np [4, R]) per segment] (numpy views)."""
    for L, (k_, v_, ks_, vs_) in rows.items():
        m = k_.shape[2]
        for gi, (kn, vn, ksn, vsn) in enumerate(kv_dict[L]):
            s0, s1 = starts[gi], starts[gi + 1]
            a, b = max(r0, s0), min(r0 + m, s1)
            if a >= b:
                continue
            kn[:, :, a - s0:b - s0] = k_[:, :, a - r0:b - r0]
            vn[:, a - s0:b - s0, :] = v_[:, a - r0:b - r0, :]
            ksn[:, a - s0:b - s0] = ks_[:, a - r0:b - r0]
            vsn[:, a - s0:b - s0] = vs_[:, a - r0:b - r0]


def vcopy_view(g, slot, lmax):
    """The GPU's V copy of engine layer slot `slot` (F8=x: e4m3, 1 byte per value) as uint8 [8, lmax, 128]: the
    layout of kernels_f8.metal f8idx(h, d, Lmax, row) = ((h * 2 + (d >> 7)) * Lmax + row) * 128 + (d & 127), i.e.
    [KV head x 2 halves of 128 dims][row][128] (NOT [4, Lmax, 256]: that view slices other rows' bytes). Row r of
    every head is [:, r, :]. The slot is the layer's index in the engine's own manifest."""
    g.v8_v16_ptr.restype, g.v8_v16_ptr.argtypes = C_.c_void_p, [C_.c_int32]
    p = g.v8_v16_ptr(slot)
    assert p, f"no V copy for engine slot {slot}"
    return np.ctypeslib.as_array((C_.c_uint8 * (8 * lmax * 128)).from_address(p)).reshape(8, lmax, 128)


class StageModel:
    """The ANE side of a layer set: the build's packages holding those layers (loaded once each), their ffn / ffn2
    entries, and INT8 KV segments (KV8 layout of the served build) for their attention layers up to ctx rows."""

    def __init__(self, build, layers, ctx, head=None, log=print, loader=None):
        import coreai_bridge as B
        import qwen38_kv_cache as KC
        self.B, self.KC, self.log = B, KC, log
        loader = loader or (lambda p, fns: B.Model(str(p), compute="ane"))   # loader(path, functions) -> Model
        self.build = Path(build)
        self.man = json.loads((self.build / "manifest.json").read_text())
        self.layers = sorted(layers)
        self.taps = [t for t in self.man["taps"] if t in set(self.layers)]
        lset = set(self.layers)
        files, self.fns, self.fns2, self.att_layers, self.gdn_layers = {}, {}, {}, [], []
        t0 = time.time()
        for ch in self.man["chunks"]:
            a, b = ch["layers"]
            mine = [L for L in range(a, b + 1) if L in lset]
            if not mine:
                continue
            assert len(mine) == b - a + 1, f"a layer set must hold whole chunks: {ch['file']} {a}-{b}"
            if ch["file"] not in files:
                files[ch["file"]] = loader(self.build / ch["file"], [f"ffn_L{L}" for L in mine] + [f"ffn2_L{L}" for L in mine])
            m = files[ch["file"]]
            for L in mine:
                self.fns[L] = m.function(f"ffn_L{L}")
                self.fns2[L] = m.function(f"ffn2_L{L}")
            self.att_layers += [a + j for j in ch["att_j"]]
            self.gdn_layers += [a + j for j in ch["gdn_j"]]
        self.models = files
        log(f"pp2: {len(files)} packages, layers {self.layers[0]}-{self.layers[-1]} ({len(self.att_layers)} attention, "
            f"{len(self.gdn_layers)} DeltaNet), loaded in {time.time() - t0:.1f}s")
        # INT8 KV segments (served KV8 layout: k [4, 256, rows] int8 dim-major, v [4, rows, 256] int8, ks / vs [4, rows] fp16)
        self.kv_seg = self.man["kv_seg"]
        self.starts = KC.seg_starts(self.kv_seg, ctx)
        self.ctx = self.starts[-1]
        self.kv = {}
        for L in self.att_layers:
            segs = []
            for gi in range(len(self.starts) - 1):
                r = self.starts[gi + 1] - self.starts[gi]
                bk, bv = B.Buffer((4, 256, r), "int8"), B.Buffer((4, r, 256), "int8")
                bks, bvs = B.Buffer((4, r), "float16"), B.Buffer((4, r), "float16")
                for b_ in (bk, bv, bks, bvs):
                    b_.np[...] = 0
                segs.append((bk, bv, bks, bvs))
            self.kv[L] = segs
        mbytes = sum(b_.nbytes for s in self.kv.values() for t in s for b_ in t) / 1e6
        log(f"pp2: KV8 segments {self.starts} for {len(self.att_layers)} layers, {mbytes:.0f} MB")
        self.head = loader(Path(head), ["h8"]).function("h8") if head else None

    def kv_hashes(self, p0, n):
        """sha1 of each attention layer's KV rows [p0, p0 + n) (k, v, ks, vs), one layer at a time (no big copies)."""
        out = {}
        for L in self.kv:
            r = self.kv_rows(p0, n, layers=[L])[L]
            out[L] = [hashlib.sha1(np.ascontiguousarray(x)).hexdigest() for x in r]
        return out

    def kv_rows(self, p0, n, layers=None):
        """KV rows [p0, p0 + n) of every attention layer: {L: (k [4, 256, n], v [4, n, 256], ks [4, n], vs [4, n])}."""
        out = {}
        for L, segs in self.kv.items():
            if layers is not None and L not in layers:
                continue
            parts = [[], [], [], []]
            for gi, (bk, bv, bks, bvs) in enumerate(segs):
                s0, s1 = self.starts[gi], self.starts[gi + 1]
                a, b = max(p0, s0), min(p0 + n, s1)
                if a >= b:
                    continue
                parts[0].append(np.array(bk.np[:, :, a - s0:b - s0]))
                parts[1].append(np.array(bv.np[:, a - s0:b - s0, :]))
                parts[2].append(np.array(bks.np[:, a - s0:b - s0]))
                parts[3].append(np.array(bvs.np[:, a - s0:b - s0]))
            out[L] = (np.concatenate(parts[0], 2), np.concatenate(parts[1], 1), np.concatenate(parts[2], 1),
                      np.concatenate(parts[3], 1))
        return out


class V8Stage:
    """The GPU engine (one per process, all of the process's layers) + the V8 schedule over any sub-range."""

    def __init__(self, sm, gpu_manifest, engine_dir, dylib="libgpu_v8_f8q_uwlr.dylib", streams=8, k8v16=True,
                 lmax=98304, gpu_inflight=2, log=print):
        B = sm.B
        self.sm, self.B, self.log, self.inflight = sm, B, log, gpu_inflight
        gl = json.loads(Path(gpu_manifest).read_text())["layers"]
        assert sorted(L["i"] for L in gl) == sm.layers, "the GPU manifest must hold exactly the stage's layers"
        assert streams % 2 == 0
        self.NS = streams
        f0 = sm.fns[sm.layers[0]]
        self.xa = [f0.buffer("input", "x") for _ in range(streams)]    # GPU out -> ANE in
        self.xb = [f0.buffer("output", "y") for _ in range(streams)]   # ANE out -> GPU in
        assert list(self.xa[0].strides) == [H * TP, TP, TP, 1] and list(self.xb[0].strides) == [H * TP, TP, TP, 1]
        self.UNITS = [(2 * p, 2 * p + 1) for p in range(streams // 2)]
        self.uplans = [{L: B.Plan([sm.fns2[L].bind({"xa": self.xa[u[0]], "xb": self.xa[u[1]]},
                                                   {"ya": self.xb[u[0]], "yb": self.xb[u[1]]})]) for L in sm.layers}
                       for u in self.UNITS]
        os.environ["KV8"] = "1"
        if k8v16:
            os.environ["K8V16"] = "1"
        self.k8v16, self.lmax = k8v16, lmax
        os.environ.update({"V8_MANIFEST": str(gpu_manifest), "V8_KERNELS": str(Path(engine_dir) / "kernels.metal"),
                           "NT": str(2 * TP), "LMAX": str(lmax)})
        g = C_.CDLL(str(Path(engine_dir) / dylib))
        g.v8_init.restype = C_.c_int32
        g.v8_wrap.restype, g.v8_wrap.argtypes = C_.c_int32, [C_.c_void_p, C_.c_size_t]
        g.v8_wait2.restype, g.v8_wait2.argtypes = C_.c_double, [C_.c_int32, C_.POINTER(C_.c_double)]
        g.v8_submit_pair.restype, g.v8_submit_pair.argtypes = C_.c_int32, [C_.c_int32] * 6
        g.v8_submit_pair_nv.restype, g.v8_submit_pair_nv.argtypes = C_.c_int32, [C_.c_int32] * 7
        g.v8_state.restype, g.v8_state.argtypes = C_.c_int32, [C_.c_int32, C_.c_void_p, C_.c_void_p]
        g.v8_set_state.restype, g.v8_set_state.argtypes = C_.c_int32, [C_.c_int32, C_.c_void_p, C_.c_void_p]
        g.v8_kv8_seg.restype, g.v8_kv8_seg.argtypes = C_.c_int32, [C_.c_int32] * 12
        g.v8_reset.restype = None
        if hasattr(g, "v8_kv8_v16_fill_from"):
            g.v8_kv8_v16_fill_from.restype, g.v8_kv8_v16_fill_from.argtypes = C_.c_double, [C_.c_int32, C_.c_int32]
        self.g = g
        nlay = g.v8_init()
        log(f"pp2: GPU engine {dylib}, {nlay} layers, {streams} streams, KV8{' + K8V16' if k8v16 else ''}")
        assert nlay == len(sm.layers)
        if hasattr(g, "v8_variant"):
            vb_ = C_.create_string_buffer(4096)
            g.v8_variant.restype, g.v8_variant.argtypes = C_.c_int32, [C_.c_char_p, C_.c_int32]
            g.v8_variant(vb_, 4096)
            log(f"pp2: variant {vb_.value.decode().split(' | kernels=')[0]}")
        self.wa = [g.v8_wrap(x.address, x.nbytes) for x in self.xa]
        self.wb = [g.v8_wrap(x.address, x.nbytes) for x in self.xb]
        assert min(self.wa + self.wb) >= 0
        n = 0
        for L, segs in sm.kv.items():
            for gi, (bk, bv, bks, bvs) in enumerate(segs):
                rows = sm.starts[gi + 1] - sm.starts[gi]
                hs = [g.v8_wrap(b_.address, b_.nbytes) for b_ in (bk, bv, bks, bvs)]
                assert min(hs) >= 0
                kn, vn, ksn = bk.np, bv.np, bks.np
                assert g.v8_kv8_seg(L, sm.starts[gi], rows, *hs, kn.strides[0], kn.strides[1], vn.strides[0],
                                    vn.strides[1], ksn.strides[0] // 2) > 0
                n += 1
        log(f"pp2: {n} KV segments registered")
        self.v16_ok = 0
        if sm.head is not None:
            self.hx = sm.head.buffer("input", "x")
            self.hout = {n_: sm.head.buffer("output", n_) for n_ in sm.head.output_names}
            self.hplan = B.Plan([sm.head.bind({"x": self.hx}, self.hout)])

    def reset(self):
        self.g.v8_reset()
        self.v16_ok = 0

    def head_logits(self, h):
        hx = self.hx.np
        hx[:] = 0
        hx[0, :, 0, 0] = h
        self.hplan.run()
        return np.array(self.hout["logits"].np[0], np.float32)

    def states(self, layers=None):
        """DeltaNet states of the given (default: all of the process's) DeltaNet layers: {L: (conv [3, 10240], rec [48, 128, 128])}."""
        out = {}
        for L in (layers if layers is not None else self.sm.gdn_layers):
            cb, rb = np.empty((3, 10240), np.float16), np.empty((48, 128, 128), np.float16)
            assert self.g.v8_state(L, cb.ctypes.data, rb.ctypes.data) == 0
            out[L] = (cb, rb)
        return out

    def run_range(self, L0, L1, n, p0=0, x0=None, src=None, sink=None, reset=None, keep_taps=True, want=None,
                  snap_at=()):
        """Positions [p0, p0 + n) through layers [L0, L1) of this process. x0: [n, 5120] fp16 input rows of layer L0
        (embedding rows when L0 == 0), else src(k) -> [64, 5120] fp16 residual after layer L0 - 1 for block k (64-row
        blocks of the padded span, may block). sink(k, h) gets every block's residual after layer L1 - 1 (must not
        block). reset: fresh GPU state (default: p0 == 0 and L0 == the process's first layer). want(k): tap blocks.
        snap_at: DeltaNet state captures (returned as caps)."""
        g, sm = self.g, self.sm
        LR = [L for L in sm.layers if L0 <= L < L1]
        assert LR == list(range(L0, L1)), (L0, L1, sm.layers)
        assert p0 % (2 * TP) == 0 and n > 0
        t_in = time.perf_counter()
        n_pad = -(-n // (2 * TP)) * 2 * TP
        if reset is None:
            reset = p0 == 0 and L0 == sm.layers[0]
        if reset:
            self.reset()
        if self.k8v16 and p0 > 0 and hasattr(g, "v8_kv8_v16_fill_from") and self.v16_ok < p0:
            assert g.v8_kv8_v16_fill_from(self.v16_ok // TP * TP, p0) >= 0
            self.v16_ok = p0
        assert p0 + n_pad <= sm.ctx, ("context too small", p0 + n_pad, sm.ctx)
        if x0 is not None:
            x0 = np.asarray(x0, np.float16)
            assert x0.shape == (n, H)
            if n_pad > n:
                x0 = np.concatenate([x0, np.repeat(x0[-1:], n_pad - n, 0)])
            fill = lambda k: x0[k * TP:(k + 1) * TP]  # noqa: E731
        else:
            assert src is not None
            fill = src
        taps = [t for t in sm.taps if L0 <= t < L1]
        t_s = time.perf_counter()
        r = schedule(self, LR, n, p0, fill, sink=sink, taps=taps, want=want, snap_at=snap_at, gdn=sm.gdn_layers,
                     keep_taps=keep_taps)
        self.v16_ok = max(self.v16_ok, p0 + n)
        return {"tokens": n, "padded": n_pad - n, "layers": [L0, L1], "seconds": r["seconds"],
                "setup_s": t_s - t_in,
                "tok_s": n / r["seconds"], "ane_busy_s": r["ane_busy_s"], "wait_in_s": r["wait_in_s"],
                "last_h": r["last_h"], "taps": r["feats"], "caps": r["caps"]}

    def sync(self, p0, r0, kv_rows, states):
        """Warm continuation: this Mac's layers' KV rows [r0, p0) (written elsewhere, e.g. by decode on the other Mac)
        and every DeltaNet state at p0. The V copy of those rows is refilled from the INT8 rows, as the single-Mac
        engine does for decode-written rows."""
        sm, g = self.sm, self.g
        write_kv_rows({L: [(bk.np, bv.np, bks.np, bvs.np) for (bk, bv, bks, bvs) in segs] for L, segs in sm.kv.items()},
                      sm.starts, r0, kv_rows)
        self.v16_ok = min(self.v16_ok, r0)
        if self.k8v16 and hasattr(g, "v8_kv8_v16_fill_from") and self.v16_ok < p0:
            assert g.v8_kv8_v16_fill_from(self.v16_ok // TP * TP, p0) >= 0
            self.v16_ok = p0
        for L, (c_, r_) in states.items():
            c_, r_ = np.ascontiguousarray(c_, np.float16), np.ascontiguousarray(r_, np.float16)
            assert g.v8_set_state(L, c_.ctypes.data, r_.ctypes.data) == 0

    def vcopy_rows(self, p0, n):
        """The GPU's own V copy rows [p0, p0 + n) of every attention layer: {L: uint8 [8, n, 128]}."""
        return {L: np.array(vcopy_view(self.g, self.sm.layers.index(L), self.lmax)[:, p0:p0 + n, :])
                for L in self.sm.att_layers}
