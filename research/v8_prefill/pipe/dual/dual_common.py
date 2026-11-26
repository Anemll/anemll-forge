"""Dual-branch tree verify across two Macs (25 Nov 2026, branch RDMA): shared pieces of the controller (m6,
dual_tree.py) and the verify replica (m6b, dual_replica.py).

State model (qwen38_coreai_model.CoreAIQwen, the served bridge): between verify calls a request's target state is
  * every chunk's DeltaNet buffers ch["curw"] (rec / conv / pend per DeltaNet layer; snapshot() copies exactly these),
  * pos / pending / ctx, and the KV cache rows [0, hi) (masked by position).
A verify call (tree or chain entry) commits the previous cycle's pending rows into rec, writes this cycle's per-row
pending tape (pend rows b0 + r for b0 in 0, P, 2P and the cum column 3P) and conv rows 3 + r into the other parity
set (then current), and its new K / V rows into the entry's outputs ch["ow"][entry] (k<j>_new / v<j>_new [:, r]).
compact(path) moves the accepted rows to 0..k; accept(k + 1) appends K / V rows 0..k to the cache and sets pending.
So after both Macs ran one verify call each (the same anchor, the same committed history), they differ only in those
per-row slots: copying rows 0..k of them from the Mac whose tree won makes both states identical.
"""
import numpy as np


# ---- per-cycle rows (after compact: the accepted path in rows 0..k1 - 1) ----
# small: the entry's new K / V rows (read by accept(), overwritten by the next call of the entry);
# big: the DeltaNet pending tape and conv rows (~57 KB per row and layer; read only by the next verify call)
def rows_small(mb, k1):
    out = {}
    for ci, ch in enumerate(mb.chunks):
        ow = ch["ow"][mb._last]
        for j in ch["att_j"]:
            out[f"kn{ci}_{j}"] = np.array(ow[f"k{j}_new"][:, :k1])
            out[f"vn{ci}_{j}"] = np.array(ow[f"v{j}_new"][:, :k1])
    return out


def rows_big(mb, k1, curw=None):
    P, out = mb.P, {}
    for ci, ch in enumerate(mb.chunks):
        w = ch["curw"] if curw is None else curw[ci]
        for j in ch["gdn_j"]:
            pend, conv = w[f"pend{j}"], w[f"conv{j}"]
            out[f"pa{ci}_{j}"] = np.stack([np.array(pend[:, b0:b0 + k1]) for b0 in (0, P, 2 * P)])
            out[f"pc{ci}_{j}"] = np.array(pend[:, 3 * P, :k1])
            out[f"cv{ci}_{j}"] = np.array(conv[3:3 + k1])
    return out


def apply_small(mb, pay, k1):
    for ci, ch in enumerate(mb.chunks):
        ow = ch["ow"][mb._last]
        for j in ch["att_j"]:
            ow[f"k{j}_new"][:, :k1] = pay[f"kn{ci}_{j}"]
            ow[f"v{j}_new"][:, :k1] = pay[f"vn{ci}_{j}"]


def apply_big(mb, pay, k1, curw=None):
    P = mb.P
    for ci, ch in enumerate(mb.chunks):
        w = ch["curw"] if curw is None else curw[ci]
        for j in ch["gdn_j"]:
            pend, conv = w[f"pend{j}"], w[f"conv{j}"]
            pa = pay[f"pa{ci}_{j}"]
            for i, b0 in enumerate((0, P, 2 * P)):
                pend[:, b0:b0 + k1] = pa[i]
            pend[:, 3 * P, :k1] = pay[f"pc{ci}_{j}"]
            conv[3:3 + k1] = pay[f"cv{ci}_{j}"]


def rows_payload(mb, k1):
    P, out = mb.P, {}
    for ci, ch in enumerate(mb.chunks):
        w = ch["curw"]
        for j in ch["gdn_j"]:
            pend, conv = w[f"pend{j}"], w[f"conv{j}"]
            out[f"pa{ci}_{j}"] = np.stack([np.array(pend[:, b0:b0 + k1]) for b0 in (0, P, 2 * P)])
            out[f"pc{ci}_{j}"] = np.array(pend[:, 3 * P, :k1])
            out[f"cv{ci}_{j}"] = np.array(conv[3:3 + k1])
        ow = ch["ow"][mb._last]
        for j in ch["att_j"]:
            out[f"kn{ci}_{j}"] = np.array(ow[f"k{j}_new"][:, :k1])
            out[f"vn{ci}_{j}"] = np.array(ow[f"v{j}_new"][:, :k1])
    return out


def apply_rows(mb, pay, k1):
    """The winner's rows 0..k1 - 1 into this bridge's current buffers (its own verify call's outputs), before accept."""
    P = mb.P
    for ci, ch in enumerate(mb.chunks):
        w = ch["curw"]
        for j in ch["gdn_j"]:
            pend, conv = w[f"pend{j}"], w[f"conv{j}"]
            pa = pay[f"pa{ci}_{j}"]
            for i, b0 in enumerate((0, P, 2 * P)):
                pend[:, b0:b0 + k1] = pa[i]
            pend[:, 3 * P, :k1] = pay[f"pc{ci}_{j}"]
            conv[3:3 + k1] = pay[f"cv{ci}_{j}"]
        ow = ch["ow"][mb._last]
        for j in ch["att_j"]:
            ow[f"k{j}_new"][:, :k1] = pay[f"kn{ci}_{j}"]
            ow[f"v{j}_new"][:, :k1] = pay[f"vn{ci}_{j}"]


# ---- full state (request start, after any change the replica did not mirror) ----
def _kv_segments(mb):
    import qwen38_kv_cache as KC
    return KC.seg_starts(mb.kv_seg, mb.cap(mb.ctx))


def state_payload(mb, r0, r1):
    meta = {"pos": int(mb.pos), "pending": int(mb.pending), "ctx": int(mb.ctx), "hi": int(mb.hi), "r0": int(r0),
            "r1": int(r1)}
    arrays = {}
    for ci, ch in enumerate(mb.chunks):
        for n, w in ch["curw"].items():
            arrays[f"s{ci}_{n}"] = np.array(w)
    starts = _kv_segments(mb)
    for ci, ch in enumerate(mb.chunks):
        kv = mb.kv[ci]
        for j in ch["att_j"]:
            parts = {p: [] for p in ("k", "v", "ks", "vs")}
            for gi in range(len(starts) - 1):
                s0, s1 = starts[gi], starts[gi + 1]
                a, b = max(r0, s0), min(r1, s1)
                if a >= b:
                    continue
                parts["k"].append(np.array(kv[f"k{j}_{gi}"][1][:, :, a - s0:b - s0]))
                parts["v"].append(np.array(kv[f"v{j}_{gi}"][1][:, a - s0:b - s0]))
                parts["ks"].append(np.array(kv[f"ks{j}_{gi}"][1][:, a - s0:b - s0]))
                parts["vs"].append(np.array(kv[f"vs{j}_{gi}"][1][:, a - s0:b - s0]))
            if parts["k"]:
                arrays[f"k{ci}_{j}"] = np.concatenate(parts["k"], 2)
                arrays[f"v{ci}_{j}"] = np.concatenate(parts["v"], 1)
                arrays[f"ks{ci}_{j}"] = np.concatenate(parts["ks"], 1)
                arrays[f"vs{ci}_{j}"] = np.concatenate(parts["vs"], 1)
    return meta, arrays


def apply_state(mb, meta, arrays):
    pos, ctx = int(meta["pos"]), int(meta["ctx"])
    mb.pos = pos
    if mb.ctx != ctx:
        mb.resize(ctx)
    for ci, ch in enumerate(mb.chunks):
        for n, w in ch["curw"].items():
            w[:] = arrays[f"s{ci}_{n}"]
    r0, r1 = int(meta["r0"]), int(meta["r1"])
    starts = _kv_segments(mb)
    for ci, ch in enumerate(mb.chunks):
        kv = mb.kv[ci]
        for j in ch["att_j"]:
            if f"k{ci}_{j}" not in arrays:
                continue
            k_, v_, ks_, vs_ = (arrays[f"{p}{ci}_{j}"] for p in ("k", "v", "ks", "vs"))
            for gi in range(len(starts) - 1):
                s0, s1 = starts[gi], starts[gi + 1]
                a, b = max(r0, s0), min(r1, s1)
                if a >= b:
                    continue
                kv[f"k{j}_{gi}"][1][:, :, a - s0:b - s0] = k_[:, :, a - r0:b - r0]
                kv[f"v{j}_{gi}"][1][:, a - s0:b - s0] = v_[:, a - r0:b - r0]
                kv[f"ks{j}_{gi}"][1][:, a - s0:b - s0] = ks_[:, a - r0:b - r0]
                kv[f"vs{j}_{gi}"][1][:, a - s0:b - s0] = vs_[:, a - r0:b - r0]
    mb.pending = int(meta["pending"])
    mb.hi = int(meta["hi"])   # the controller's high-water mark: rows above it now equal the controller's (never written)


# ---- tree B (drafter information only; the E0 replay's variants a and d) ----
def keys_of(parent, tok):
    k = [()]
    for r in range(1, len(tok)):
        k.append(k[int(parent[r])] + (int(tok[r]),))
    return k


def closure(key):
    return [key[:m] for m in range(0, len(key) + 1)]


def tree_rows(anchor, keys):
    """A rooted key set (closed under prefixes, () = the anchor) -> (parent, tok, depth) rows in topological order."""
    order = sorted(keys, key=lambda k: (len(k), k))
    row = {k: i for i, k in enumerate(order)}
    parent = np.array([-1] + [row[k[:-1]] for k in order[1:]], np.int64)
    tok = np.array([anchor] + [k[-1] for k in order[1:]], np.int64)
    depth = np.array([len(k) for k in order], np.int64)
    return parent, tok, depth, order


def tree_b(keysA, pool_keys, lookup=None, rows=8):
    """Tree B: the lookup chain when it adds a node outside tree A, else the next drafter pool nodes (best-first order)
    not in A, each with its missing ancestors while 8 rows allow. Short trees are filled with tree A's nodes (prefix-
    closed), so B always has `rows` rows. Returns (keys, kind) or (None, None) when B would add nothing."""
    setA = set(keysA)
    if lookup:
        L = set(closure(tuple(int(t) for t in lookup[:rows - 1])))
        if not L <= setA:
            return _fill(L, keysA, rows), "lookup"
    B = {()}
    for k in pool_keys[1:]:
        if k in setA or k in B:
            continue
        need = [c for c in closure(k) if c not in B]
        if len(B) + len(need) <= rows:
            B.update(need)
        if len(B) == rows:
            break
    if B <= setA:
        return None, None
    return _fill(B, keysA, rows), "tree"


def _fill(B, keysA, rows):
    B = set(B)
    for k in keysA:
        if len(B) >= rows:
            break
        if k not in B and all(c in B for c in closure(k)[:-1]):
            B.add(k)
    assert len(B) == rows, (len(B), rows)
    return B


def greedy_walk(lg, parent, tok, stops, argmax):
    """The served greedy walk (tree_verify.Tree.cycle) on one tree, without side effects: (path rows, next token)."""
    kids = {}
    for r in range(1, len(tok)):
        kids.setdefault(int(parent[r]), {})[int(tok[r])] = r
    v, path = 0, [0]
    while True:
        a = argmax(lg[v])
        c = kids.get(v, {}).get(a)
        if c is None or a in stops:
            return path, a
        path.append(c)
        v = c


def fingerprint(row):
    """A bit-level fingerprint of a logits row (any bit change changes it, up to 2^-32 collisions): zlib.crc32 of
    the raw bytes plus the dtype size (C, ~0.1 ms per 248K-entry row)."""
    import zlib
    a = np.ascontiguousarray(row)
    return f"{zlib.crc32(memoryview(a).cast('B')):08x}{a.dtype.itemsize}"


def fp_bytes(a):
    """fingerprint() over an array's raw bytes (any dtype / shape)."""
    import zlib
    a = np.ascontiguousarray(a)
    return f"{zlib.crc32(memoryview(a).cast('B')):08x}{a.nbytes:x}"


def state_fingerprints(mb, r1=None):
    """Debug: fingerprints of the whole decode state (every chunk's DeltaNet buffers, every attention layer's KV rows
    [0, r1), r1 = hi by default) + pos / pending / ctx / hi, to locate a controller / replica divergence."""
    r1 = int(mb.hi if r1 is None else r1)
    out = {"pos": int(mb.pos), "pending": int(mb.pending), "ctx": int(mb.ctx), "hi": int(mb.hi)}
    for ci, ch in enumerate(mb.chunks):
        for n, w in ch["curw"].items():
            out[f"s{ci}_{n}"] = fp_bytes(w)
    meta, arrays = state_payload(mb, 0, r1)
    for k, a in arrays.items():
        if not k.startswith("s"):
            out[f"kv_{k}"] = fp_bytes(a)
    return out


def input_fingerprints(mb):
    """Debug, right after a verify call: fingerprints of what the call read: every shared input buffer (mb.inp), the
    current mask, the input-state parity set (stw[1 - par] after the flip) and the KV segment buffers' rows [0, pos)."""
    out = {f"inp_{n}": fp_bytes(v[1]) for n, v in mb.inp.items()}
    out["mask"] = fp_bytes(mb.mask[1])
    out["par"] = int(mb.par)
    for ci, ch in enumerate(mb.chunks):
        for n, w in ch["stw"][1 - mb.par].items():
            out[f"in{ci}_{n}"] = fp_bytes(w)
    meta, arrays = state_payload(mb, 0, int(mb.pos))
    for k, a in arrays.items():
        if not k.startswith("s"):
            out[f"kv_{k}"] = fp_bytes(a)
    return out


def kv_rows_zero(mb, r0, r1):
    """True when every attention layer's KV rows [r0, r1) are zero here (newly bound segments never written)."""
    starts = _kv_segments(mb)
    for ci, ch in enumerate(mb.chunks):
        kv = mb.kv[ci]
        for j in ch["att_j"]:
            for gi in range(len(starts) - 1):
                s0, s1 = starts[gi], starts[gi + 1]
                a, b = max(r0, s0), min(r1, s1)
                if a >= b:
                    continue
                for p in ("k", "v", "ks", "vs"):
                    v = kv[f"{p}{j}_{gi}"][1]
                    if (v[:, :, a - s0:b - s0] if p == "k" else v[:, a - s0:b - s0]).any():
                        return False
    return True


def zero_kv_rows(mb, r0, r1):
    starts = _kv_segments(mb)
    for ci, ch in enumerate(mb.chunks):
        kv = mb.kv[ci]
        for j in ch["att_j"]:
            for gi in range(len(starts) - 1):
                s0, s1 = starts[gi], starts[gi + 1]
                a, b = max(r0, s0), min(r1, s1)
                if a >= b:
                    continue
                kv[f"k{j}_{gi}"][1][:, :, a - s0:b - s0] = 0
                for p in ("v", "ks", "vs"):
                    kv[f"{p}{j}_{gi}"][1][:, a - s0:b - s0] = 0
