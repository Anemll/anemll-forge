"""Runtime for the Core AI build of Qwen3.8-27B (coreai/qwen38_coreai_build.py): the AneQwen3 API
(call / accept / features / features_prefill / prefill_block / feed / step / snapshot / restore / reset / fit / resize)
over Core AI programs whose entry points share one weight copy on the ANE:
    v8_<ctx>k  (8 rows: decode / DFlash2 verify, lazy-commit DeltaNet), p<TP>_<ctx>k (TP-row prefill, manifest TP,
    64 or 32), head h8.
- Every entry point of every size is loaded up front: a context switch (resize) moves KV rows into buffers of the new
  length and switches entry points, no model reload.
- DeltaNet buffers: each call's output NDArrays are the next call's inputs (no host copies).
- KV caches: host-owned NDArrays (IOSurface) of the entry's exact length, updated in place through a writable view of the
  NDArray's own storage (its buffer-protocol pointer is stable); only the accepted rows are written.
- Loads precompiled .aimodelc packages when present and readable by this OS, else the .aimodel with a
  purge-cache-and-retry path (cached Core AI programs failed load_function under disk pressure). A .aimodelc whose
  MPSGraph package is newer than the OS's MetalPerformanceShadersGraph (e.g. 7.1.2 from Xcode-beta coreai-build on
  macOS 27.0, which reads <= 7.0.80) crashes the process on load, so it is skipped.
Two runtimes behind the same API (COREAI_BRIDGE=1 / 0; default: the bridge when its dylib exists):
- bridge (CoreAIQwenBridge): the native Swift runtime through coreai/swift_bridge
  (libcoreai_bridge.dylib + coreai_bridge.py). Every buffer is an IOSurface bound once; outputs are written in place
  (outputViews), so steady-state calls allocate nothing; all chunks (+ the head) run in one blocking call; DeltaNet
  states ping-pong between two buffer sets and chunk k's y buffer is chunk k+1's x (no host copies).
- Python binding (CoreAIQwenPy): coreai.runtime; allocates every output per call, which exhausts its IOSurface pool
  after ~1-2K calls on long runs.
    COREAI_DIR=~/Models/vq27b/coreai/full_mix25_mixer4_head4 python qwen38_coreai_model.py [prompt]"""
from __future__ import annotations

import asyncio
import ctypes
import gc
import json
import os
import re
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import coreai_compile_guide as G
from qwen38_kv_cache import (KV_INPUTS, append_rows, append_rows_seg, cache_format, cache_formats, cache_entries,
                              keep_rows, key_layout, prefill_groups, prefill_rows, put_rows, seg_starts)

# (no sklearn stub: qwen3_lut_common imports KMeans lazily; a stub made transformers think sklearn exists)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen38_ane_model as M  # noqa: E402
import ane_compile_mode as SOC  # noqa: E402

try:  # the Python binding (not needed by the bridge runtime)
    from coreai.runtime import AIModel, NDArray  # noqa: E402
    from coreai.runtime._ndarray import StorageKind  # noqa: E402
    IOS = StorageKind.IO_SURFACE
except ImportError:  # pragma: no cover
    AIModel = NDArray = StorageKind = IOS = None

COREAI_DIR = Path(os.path.expanduser(os.environ.get("COREAI_DIR", "~/Models/vq27b/coreai/full_mix25_mixer4_head4")))
CACHE = Path.home() / "Library/Caches/coreai-cache"
# Compile mode is chosen by SoC policy (scripts/ane_compile_mode.py; docs/ANE_COMPILE_MODE_POLICY.md) and applied
# at load time in CoreAIQwen and by the forge.py / coreai_compile.py entry points. The helper honors an explicit
# MPSGRAPH_ANE_BONDED_COMPILE_MODE override: H17/M5 family -> 1, H18/M6 and newer -> 2; below H17 is unsupported.
MODE_ENV = SOC.MODE_ENV
BRIDGE_DIR = Path(os.path.expanduser(os.environ.get(
    "COREAI_BRIDGE_DIR", str(Path(__file__).resolve().parents[1] / "coreai" / "swift_bridge"))))
f16 = np.float16


def _vtuple(v: str):
    return tuple(int(x) for x in v.split(".") if x.isdigit())


def _os_mpsgraph() -> str | None:
    """MPSGraph package version this OS reads (MetalPerformanceShadersGraph's short version; env COREAI_MPSGRAPH_MAX)."""
    if os.environ.get("COREAI_MPSGRAPH_MAX"):
        return os.environ["COREAI_MPSGRAPH_MAX"]
    import plistlib
    p = Path("/System/Library/Frameworks/MetalPerformanceShadersGraph.framework/Versions/A/Resources/version.plist")
    try:
        return plistlib.loads(p.read_bytes()).get("CFBundleShortVersionString")
    except OSError:
        return None


def _package_mpsgraph(path: Path) -> str | None:
    """Highest MPSGraph package version inside a compiled package (None: no MPSGraph delegate)."""
    import plistlib
    best = None
    for mf in path.rglob("manifest.plist"):
        if ".mpsgraphpackage" not in str(mf):
            continue
        try:
            for v in plistlib.loads(mf.read_bytes()).get("Package Version", {}):
                if best is None or _vtuple(v) > _vtuple(best):
                    best = v
        except Exception:  # noqa: BLE001
            continue
    return best


def readable(compiled: Path) -> tuple[bool, str]:
    """Whether this OS can load a compiled package (a too-new MPSGraph package segfaults the load)."""
    pv, ov = _package_mpsgraph(compiled), _os_mpsgraph()
    if pv and ov and _vtuple(pv) > _vtuple(ov):
        return False, f"MPSGraph package {pv} > OS {ov}"
    return True, ""


def _modes(manifests) -> set[int]:
    """aneBondedCompileMode values in MPSGraph package manifests."""
    out = set()
    for mf in manifests:
        if ".mpsgraphpackage" in str(mf):
            out.update(int(m) for m in re.findall(rb"aneBondedCompileMode\W+(\d+)", mf.read_bytes()))
    return out


def _cache_entries(path: Path) -> list[tuple[Path, set[int]]]:
    """(folder, compile modes) of this process's cached specializations of an .aimodel. The cache is keyed by OS build
    and process (bundle identifier or executable name: G.process_key), not by compile mode."""
    d = G.cache_dir(path)
    if d is None or not d.is_dir():
        return []
    return [(e, _modes(e.rglob("manifest.plist"))) for e in d.iterdir() if e.is_dir()]


def _align_mode(path: Path, log=print) -> None:
    """Drop cached specializations compiled in another ANE bonded mode. MPSGraph does not recompile them: loading a
    package cached in mode 0 with mode 2 aborts the process (failed assertion 'Unable to use cached specializations and
    original module not available')."""
    want = int(os.environ.get(MODE_ENV, "0"))
    stale = [(d, m) for d, m in _cache_entries(path) if m and m != {want}]
    for d, _ in stale:
        shutil.rmtree(d, ignore_errors=True)
    if stale:
        log(f"{path.name}: cached in ANE compile mode {sorted(set().union(*(m for _, m in stale)))}, loading with "
            f"{want}; purged {len(stale)} cache entries, recompiling (several minutes)")


def pick_package(root: Path, file: str, compiled: str | None, log=print) -> tuple[Path, Path]:
    """(package to load, source .aimodel): the .aimodelc when present, readable and compiled in the requested ANE
    mode, else the source (its cache first aligned to that mode)."""
    path = root / file
    comp = root / compiled if compiled else path.with_suffix(".aimodelc")
    if comp.exists():
        ok, why = readable(comp)
        modes, want = _modes(comp.rglob("manifest.plist")), int(os.environ.get(MODE_ENV, "0"))
        if ok and modes and modes != {want}:
            ok, why = False, f"compiled in ANE mode {sorted(modes)}, want {want}"
        if ok:
            return comp, path
        log(f"{comp.name}: {why}; loading {path.name} (specialized on first load, then cached)")
    _align_mode(path, log)
    return path, path


def use_bridge() -> bool:
    v = os.environ.get("COREAI_BRIDGE")
    if v is not None:
        return v == "1"
    return (BRIDGE_DIR / "libcoreai_bridge.dylib").exists()


def writable(nd: NDArray) -> np.ndarray:
    """Writable zero-copy numpy view of an NDArray's own storage (the constructor copies its source and numpy()
    returns fresh buffers, but the buffer-protocol pointer of the storage is stable)."""
    mv = memoryview(nd._tensor)  # noqa: SLF001
    ptr = np.frombuffer(mv, dtype=np.uint8).__array_interface__["data"][0]
    return np.ctypeslib.as_array((ctypes.c_uint8 * mv.nbytes).from_address(ptr)).view(f16).reshape(nd.shape)


def buffer(shape) -> tuple[NDArray, np.ndarray]:
    nd = NDArray(np.zeros(shape, f16), IOS)
    return nd, writable(nd)


def _spec():
    from coreai.runtime import ComputeUnitKind, SpecializationOptions
    return SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())


def _purge(path: Path) -> int:
    """Remove the Core AI cache entries of an .aimodel (forces a recompile on the next load)."""
    h = path / "main.hash"
    if not h.exists():
        return 0
    digest, n = h.read_bytes().hex(), 0
    for d in CACHE.glob(f"*/*/{digest}"):
        shutil.rmtree(d, ignore_errors=True)
        n += 1
    return n


def target_graph(man: dict) -> dict:
    """Graph options the target was converted with (qwen38_coreai_build.py: GDN_FAST, ATT_BLOCK), from the manifest's
    chunk numerics. Manifests written before these were recorded describe the release graph (GDN_FAST off, 16384)."""
    nums = [c.get("numerics") or {} for c in man.get("chunks", [])]
    recorded = bool(nums) and all("GDN_FAST" in n and "ATT_BLOCK" in n for n in nums)
    gdn = sorted({bool(n.get("GDN_FAST", False)) for n in nums}) or [False]
    att = sorted({int(n.get("ATT_BLOCK", 16384)) for n in nums}) or [16384]
    attp = sorted({int(n.get("ATT_BLOCK_PREFILL", n.get("ATT_BLOCK", 16384))) for n in nums}) or [16384]
    one = lambda v: v[0] if len(v) == 1 else v  # noqa: E731
    att8 = sorted({n.get("ATT_INT8MM", "") for n in nums}) or [""]  # 8-bit attention forms (research builds)
    by_layer = {k: v for n in nums for k, v in (n.get("ATT_INT8MM_BY_LAYER") or {}).items()}
    pf8 = sorted({n["ATT_PF8_UNIT"] for n in nums if "ATT_PF8_UNIT" in n})
    attpl = sorted({(int(n["ATT_BLOCK_PREFILL_LONG"]), int(n["PREFILL_LONG_FROM"])) for n in nums
                    if "ATT_BLOCK_PREFILL_LONG" in n})  # prefill tiles of the long context entries
    rows = {str(c): r for c, r in prefill_rows(man).items()}
    return {"gdn_fast": one(gdn), "att_block": one(att), "att_block_prefill": one(attp), "recorded": recorded,
            "att_int8mm": one(att8), "att_int8mm_by_layer": by_layer, "att_pf8_unit": one(pf8) if pf8 else None,
            **({"prefill_rows": rows} if rows else {}),
            **({"att_block_prefill_long": one([a for a, _ in attpl]), "prefill_long_from": one([f for _, f in attpl])}
               if attpl else {})}


ATT8_WORDS = [  # ATT_INT8MM forms (qwen38_coreai_build.py) in words, in reading order
    (("s8r",), "scores relative to the block maximum"),
    (("s8", "s8b"), "INT8 scores{s8}"),
    (("t8",), "INT8 s - max"),
    (("sm8",), "FP8 softmax (probabilities and sum{pf8})"),
    (("pvf8",), "FP8 PV probabilities"),
    (("pvtu",), "UINT8 PV probabilities"),
    (("pvt", "pvn", "pv"), "INT8 PV probabilities"),
]


def att8_words(forms: str, nums: dict) -> str:
    """ATT_INT8MM forms in words, e.g. INT8 scores (step 1/4), FP8 softmax (probabilities and sum, FP8 scale 1/64), ..."""
    def frac(x):
        return f"1/{round(1 / x)}" if x and abs(1 / x - round(1 / x)) < 1e-6 else f"{x}"
    have = set(filter(None, forms.split(",")))
    out = []
    for keys, words in ATT8_WORDS:
        if have & set(keys):
            unit = nums.get("ATT_S8B_UNIT", nums.get("ATT_S8_UNIT"))
            out.append(words.format(s8=f" (step {frac(unit)})" if unit else "",
                                    pf8=f", FP8 scale {frac(nums['ATT_PF8_UNIT'])}" if "ATT_PF8_UNIT" in nums else ""))
            have -= set(keys)
    out += sorted(have)  # research forms without words
    return ", ".join(out)


RELEASES = {  # published target weights (manifest "export") -> ANEMLL release
    "mix25in_mixr_lr64mix": "0.1",
    "release_vq3pA_mixh_s600_k1_mat": "0.2",
}


def model_release(man: dict) -> str | None:
    """The ANEMLL release of a build's weights: the manifest's "release" field, else its export if published (a local
    build records the export's path; its folder name is the export name)."""
    return man.get("release") or RELEASES.get(Path(man.get("export") or "").name)


def release_line(man: dict) -> str:
    rel, export = model_release(man), Path(man.get("export") or "").name or None
    if rel:
        return f"model: ANEMLL Qwen3.8-27B release {rel} (weights {export or 'not recorded'})"
    return f"model: custom build (weights {export})" if export else "model: weights not recorded in the manifest"


def graph_line(man: dict, root: Path) -> str:
    g = target_graph(man)
    fast = g["gdn_fast"] if isinstance(g["gdn_fast"], list) else int(g["gdn_fast"])
    note = "" if g["recorded"] else " (not recorded in manifest: release defaults)"
    pre = "" if g["att_block_prefill"] == g["att_block"] else f" ATT_BLOCK_PREFILL={g['att_block_prefill']}"
    if "att_block_prefill_long" in g:  # long entries' prefill tiles, and the rows per context when they differ
        pre += f" ATT_BLOCK_PREFILL_LONG={g['att_block_prefill_long']} above {g['prefill_long_from'] // 1024}K"
    if len(set((g.get("prefill_rows") or {}).values())) > 1:
        pre += f" | {prefill_groups(man)}"
    att8 = ""
    if g["att_int8mm"]:
        n0 = next((c.get("numerics") or {} for c in man.get("chunks", [])), {})
        words = att8_words(g["att_int8mm"], n0) if isinstance(g["att_int8mm"], str) else str(g["att_int8mm"])
        att8 = f" | 8-bit attention: {words} [ATT_INT8MM={g['att_int8mm']}]"
        if g["att_int8mm_by_layer"]:
            att8 += " per-layer " + ";".join(f"{k}:{v or 'FP16'}" for k, v in sorted(g["att_int8mm_by_layer"].items()))
    return f"target graph: GDN_FAST={fast} ATT_BLOCK={g['att_block']}{pre}{note}{att8} | build {root}"


class CoreAIQwen:
    """Qwen3.8-27B on the ANE through Core AI; the AneQwen3 interface (T = 8 rows per call, TP-row prefill)."""
    keys_t = False  # dim_token key cache (KV head, head dim, token); set from the manifest's key_layout

    def __init__(self, ctx=None, ladder=None, root: Path = COREAI_DIR, log=print, kv_cache_dtype="auto",
                 extra_packages=()):
        self.root, self.log = root, log
        man = json.loads((root / "manifest.json").read_text())
        self.kv_cache_dtype = cache_format(man, kv_cache_dtype)
        self.kv_cache_formats = cache_formats(man)
        self.keys_t = key_layout(man) == "dim_token"
        self.graph = target_graph(man)
        self.release = model_release(man)
        self.log(release_line(man))
        self.log(graph_line(man, root))
        if self.kv_cache_dtype in ("v8", "kv8") or len(self.kv_cache_formats) > 1:
            raise ValueError("V8/KV8/selectable KV cache requires the Swift bridge; set COREAI_BRIDGE=1")
        self.man, self.T, self.P, self.taps = man, man["T"], man["pend"], man["taps"]
        self.TP, self.ptp = man.get("TP", 0), prefill_rows(man)
        self.ladder = sorted(set(ladder or man["ctxs"]) & set(man["ctxs"]))
        # KV history rows per entry (the ANE caps [history | block] at 65536: the 64K entry holds 65472, 65536 minus
        # the 64-row prefill block)
        self.kvlen = {int(k): v for k, v in man.get("kv_len", {}).items()}
        self.pkvlen = {int(k): v for k, v in man.get("pkv_len", {}).items()}
        self.pctxs = sorted(man.get("pctxs", []))
        self.ctx = ctx or self.ladder[0]
        self.c = c = M.cfg()
        self.nkv, self.hd, hid = c["num_key_value_heads"], c["head_dim"], c["hidden_size"]
        nv, dk, dv = (c[k] for k in ("linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"))
        self.cdim = 2 * c["linear_num_key_heads"] * dk + nv * dv
        self.gshapes = {"conv": (self.P + 3, self.cdim), "rec": (nv, dk, dv), "pend": (nv, 3 * self.P + 1, dv)}
        self.loop = asyncio.new_event_loop()
        run = self.loop.run_until_complete
        self.chunks = []
        t_all = time.time()
        for ch in man["chunks"]:
            t0 = time.time()
            model, fns = run(self._load(ch["file"], ch["entries"], ch.get("compiled")))
            self.chunks.append({"model": model, "fns": fns, "names": dict(aliases), "layers": ch["layers"],
                                "gdn_j": ch["gdn_j"], "att_j": ch["att_j"], "taps": ch["taps"], "last": ch["layers"][1]})
            self.log(f"loaded {ch['file']} ({len(fns)} entries, {time.time() - t0:.0f}s)")
        self.head_model, hf = run(self._load(man["head"]["file"], ["h8"], man["head"].get("compiled")))
        self.head = hf["h8"]
        ck = M.Checkpoint()
        import torch
        self.emb = ck.embed_table()
        import rot1_runtime  # rot1: refuse timing-only builds and an embedding table from another basis
        rot1_runtime.check_build(man, Path(os.path.expanduser(os.environ.get("EMBED_NPY", "~/Models/vq27b/embed_tokens_fp16.npy"))))
        rot = int(c["head_dim"] * c["rope_parameters"]["partial_rotary_factor"])
        self.inv = 1.0 / c["rope_parameters"]["rope_theta"] ** (np.arange(0, rot, 2) / rot)
        # per-call inputs shared by every chunk (written in place)
        T, TP = self.T, self.TP or 64
        self.inp = {n: buffer(s) for n, s in (("cos", (T, rot)), ("sin", (T, rot)), ("conv_sel", (3, self.P + 3)),
                                              ("commit", (1, self.P, 1)), ("commit_last", (1, self.P, 1)),
                                              ("x", (1, hid, 1, T)), ("hx", (1, hid, 1, T)), ("xb", (1, hid, 1, T)))}
        self.pins = {tp: {n: buffer(s) for n, s in (
            ("cos", (tp, rot)), ("sin", (tp, rot)), ("conv_sel", (3, self.P + 3)), ("commit", (1, self.P, 1)),
            ("commit_last", (1, self.P, 1)), ("conv_sel_out", (3, tp + 3)), ("valid", (1, tp, 1)), ("x", (1, hid, 1, tp)),
            ("xb", (1, hid, 1, tp)))} for tp in sorted(set(self.ptp.values()) or {TP})}  # one set per prefill size
        self.pin = self.pins[max(self.pins)]
        self.pos, self.pending, self.hi = 0, 0, 0   # hi: KV rows present in the cache (snapshots may point below it)
        self.stats = {"calls": 0, "resize": []}
        self._alloc_kv(self.ctx, keep=0)
        self.reset(shrink=False)                     # start at the requested context
        self.stats = {"calls": 0, "resize": [], "load_s": time.time() - t_all}

    # ---- loading -------------------------------------------------------------------------------------------------
    async def _load(self, file: str, entries: list[str], compiled: str | None = None):
        target, path = pick_package(self.root, file, compiled, self.log)
        compiled = target if target != path else None
        for attempt in range(2):
            try:
                model = await AIModel.load(target, specialization_options=_spec())
                return model, {e: model.load_function(e) for e in entries}
            except Exception as e:  # noqa: BLE001
                if attempt or target is compiled:
                    raise
                n = _purge(path)
                self.log(f"load of {file} failed ({str(e)[:80]}); purged {n} cache entries, retrying")
                gc.collect()

    # ---- buffers -------------------------------------------------------------------------------------------------
    def cap(self, ctx: int) -> int:
        return self.kvlen.get(ctx, ctx)

    def _alloc_kv(self, ctx: int, keep: int):
        if getattr(self, "man", {}).get("kv_seg"):
            raise ValueError("a segmented-KV build (manifest kv_seg) needs the bridge runtime (CoreAIQwenBridge)")
        old = getattr(self, "kv", None)
        L = self.cap(ctx)
        self.kv = []
        for i, ch in enumerate(self.chunks):
            d = {}
            for j in ch["att_j"]:
                for s in ("k", "v"):
                    t = s == "k" and self.keys_t
                    nd, w = buffer((self.nkv, self.hd, L) if t else (self.nkv, L, self.hd))
                    if old is not None and keep:
                        keep_rows(w, old[i][f"{s}{j}"][1], keep, t)
                    d[f"{s}{j}"] = (nd, w)
            self.kv.append(d)
        self.mask = buffer((1, L))
        self.ctx = ctx

    def reset(self, shrink=True):
        """Fresh DeltaNet buffers, position 0 (KV rows are masked by position). shrink: back to the smallest context of
        the ladder, so a new conversation after a long one runs on the fastest entry again (KV rows that still fit are
        kept: restorable() tells which snapshots survive)."""
        for ch in self.chunks:
            if "curw" not in ch:  # persistent IOSurface inputs: each call's state outputs are copied into them
                bufs = {f"{n}{j}": buffer(self.gshapes[n]) for j in ch["gdn_j"] for n in ("conv", "rec", "pend")}
                ch["cur"], ch["curw"] = {n: b[0] for n, b in bufs.items()}, {n: b[1] for n, b in bufs.items()}
            for w in ch["curw"].values():
                w[:] = 0
        self.pos, self.pending = 0, 0
        if shrink and self.ctx != self.ladder[0]:
            self.resize(self.ladder[0])      # hi = rows kept

    def snapshot(self):
        """DeltaNet buffers + position / pending count; the KV cache is masked by position (not copied), so a snapshot
        stays valid while rows [0, pos) are in the cache (restorable)."""
        return {"pos": self.pos, "pending": self.pending, "ctx": self.ctx,
                "states": [{n: w.copy() for n, w in ch["curw"].items()} for ch in self.chunks]}

    def restorable(self, snap) -> bool:
        """False when a context shrink dropped KV rows the snapshot needs (restore would raise)."""
        return snap["pos"] <= min(self.hi, self.cap(self.ctx))

    def restore(self, snap):
        """Back to a snapshot; shrinks to the smallest context entry that holds its position (e.g. a new conversation
        restoring the shared system-prompt snapshot after a long one). Raises ValueError if not restorable()."""
        if not self.restorable(snap):
            raise ValueError(f"snapshot at {snap['pos']} needs KV rows no longer cached (rows kept {self.hi}, "
                             f"ctx {self.ctx}); restart from scratch")
        for ch, saved in zip(self.chunks, snap["states"]):
            for n, v in saved.items():
                ch["curw"][n][:] = v
        self.pos, self.pending = snap["pos"], snap["pending"]
        tgt = next(s for s in self.ladder if self.cap(s) >= self.pos)
        if tgt < self.ctx:
            self.resize(tgt)

    def resize(self, ctx: int):
        """Switch every chunk to the entry points of another context length (all loaded): new KV buffers, rows [0, hi)
        moved; DeltaNet buffers and position unchanged."""
        assert ctx in self.ladder and self.pos <= self.cap(ctx)
        t0, old = time.time(), self.ctx
        keep = min(self.hi, self.cap(ctx))
        self._alloc_kv(ctx, keep)
        self.hi = keep
        ev = {"from": old, "to": ctx, "pos": self.pos, "ms": 1e3 * (time.time() - t0)}
        self.stats["resize"].append(ev)
        if getattr(self, "kv_seg", 0):
            self.log(f"[ctx] {old} -> {ctx} at pos {self.pos}: segments bound, no KV rows copied ({ev['ms']:.0f} ms)")
        else:
            self.log(f"[ctx] {old} -> {ctx} at pos {self.pos}: {keep} KV rows moved in {ev['ms']:.0f} ms")
        return ev

    def fit(self, need: int) -> bool:
        if need <= self.cap(self.ctx):
            return True
        nxt = next((s for s in self.ladder if self.cap(s) >= need), None)
        if nxt is None:
            return False
        self.resize(nxt)
        return True

    # ---- calls ---------------------------------------------------------------------------------------------------
    def _common(self, d, p0, n, rows):
        pos = np.minimum(np.arange(p0, p0 + rows), p0 + n - 1)
        ang = np.concatenate([np.outer(pos, self.inv)] * 2, axis=1)
        d["cos"][1][:] = np.cos(ang)
        d["sin"][1][:] = np.sin(ang)
        k = self.pending
        sel = d["conv_sel"][1]
        sel[:] = 0
        sel[np.arange(3), k + np.arange(3)] = 1
        d["commit"][1][:] = 0
        d["commit"][1][0, :k] = 1
        d["commit_last"][1][:] = 0
        if k:
            d["commit_last"][1][0, k - 1] = 1
        m = self.mask[1]
        m[:] = -1e4
        m[0, :p0] = 0

    async def _run_chunks(self, entry: str, d: dict, x: NDArray):
        """All chunks in order. Outputs are fresh NDArrays; binding them as the next call's inputs costs ~3 ms per call
        (conversion), so the DeltaNet states and the hidden state are copied into persistent IOSurface inputs instead
        (coreai_output_cost.py: 4.5 -> 2.7 ms per call at a chunk's I/O shapes)."""
        shared = {n: d[n][0] for n in d if n not in ("x", "hx", "xb")}
        shared["mask"] = self.mask[0]
        xb = d["xb"]
        for i, ch in enumerate(self.chunks):
            ins = {**shared, "x": x, **ch["cur"], **{n: v[0] for n, v in self.kv[i].items()}}
            out = await ch["fns"][entry](inputs=ins)
            for n, w in ch["curw"].items():
                w[:] = writable(out[f"{n}_out"])
            ch["last_out"] = out
            xb[1][:] = writable(out["y"])
            x = xb[0]
        return x

    def call(self, ids, logits=True):
        """Run len(ids) <= T tokens at pos (committed by accept). Returns logits (n, vocab) fp16; logits=False skips
        the output head and returns None (prompt blocks whose logits are discarded)."""
        T, n, p0 = self.T, len(ids), self.pos
        assert 0 < n <= T
        if not self.fit(p0 + n):
            raise ValueError(f"{p0 + n} positions exceed the largest context {self.cap(self.ladder[-1])}")
        d = self.inp
        xw = d["x"][1]
        xw[:] = 0
        xw[0, :, 0, :n] = self.emb[ids].T
        self._common(d, p0, n, T)
        entry = f"v8_{self.ctx // 1024}k"

        async def go():
            y = await self._run_chunks(entry, d, d["x"][0])
            return await self.head(inputs={"x": y}) if logits else None
        out = self.loop.run_until_complete(go())
        self.stats["calls"] += 1
        self._n, self._prefill = n, False
        return out["logits"].numpy()[:n] if logits else None

    def accept(self, k: int):
        """Commit the first k rows of the last call: their K / V rows go into the caches (rejected rows never do)."""
        assert 0 <= k <= self._n
        if k:
            for i, ch in enumerate(self.chunks):
                out = ch["last_out"]
                for n_, (_, w) in self.kv[i].items():
                    put_rows(w, out[f"{n_}_new"].numpy()[:, :k], self.pos, k, n_[0] == "k" and self.keys_t)
        self.pending, self.pos = k, self.pos + k
        self.hi = max(self.hi, self.pos)

    def step(self, token):
        logits = self.call([token])[0]
        self.accept(1)
        return logits

    def tp(self, ctx=None) -> int:
        """Rows of the prefill entry of a context entry (default: the current one), 0 without one: a build may prefill
        its short contexts with more rows than its long ones (builder TPS_LONG)."""
        return self.ptp.get(self.ctx if ctx is None else ctx, 0)

    def has_prefill(self) -> bool:
        """A prefill entry for the current length whose KV history matches the verify entries' buffers."""
        tp = self.tp()
        return bool(tp) and f"p{tp}_{self.ctx // 1024}k" in self.chunks[0]["fns"] and \
            self.pkvlen.get(self.ctx, self.ctx) == self.cap(self.ctx)

    def prefill_block(self, ids, logits=True):
        """Up to tp() tokens through the current entry's p<rows> entry points, all committed. Returns the last token's
        logits; logits=False skips the output head and returns None."""
        n, p0 = len(ids), self.pos
        if not self.fit(p0 + n):
            raise ValueError(f"{p0 + n} positions exceed the largest context {self.ladder[-1]}")
        TP = self.tp()
        assert 0 < n <= TP, (n, TP)
        entry = f"p{TP}_{self.ctx // 1024}k"
        if not any(entry in ch["fns"] for ch in self.chunks[:1]):
            raise ValueError(f"no prefill entry {entry}")
        d = self.pins[TP]
        xw = d["x"][1]
        xw[:] = 0
        xw[0, :, 0, :n] = self.emb[ids].T
        self._common(d, p0, n, TP)
        so = d["conv_sel_out"][1]
        so[:] = 0
        so[np.arange(3), n + np.arange(3)] = 1
        d["valid"][1][:] = 0
        d["valid"][1][0, :n, 0] = 1

        async def go():
            y = await self._run_chunks(entry, d, d["x"][0])
            if not logits:
                return None
            hx = self.inp["hx"][1]
            hx[:] = 0
            hx[0, :, 0, 0] = y.numpy()[0, :, 0, n - 1]
            return await self.head(inputs={"x": self.inp["hx"][0]})
        out = self.loop.run_until_complete(go())
        for i, ch in enumerate(self.chunks):
            o = ch["last_out"]
            for n_, (_, w) in self.kv[i].items():
                put_rows(w, o[f"{n_}_new"].numpy()[:, :n], p0, n, n_[0] == "k" and self.keys_t)
        self.pending, self.pos, self._nP = 0, p0 + n, n
        self.hi = max(self.hi, self.pos)
        self.stats["calls"] += 1
        self._prefill = True
        return out["logits"].numpy()[0] if logits else None

    def _features(self, n):
        taps = {}
        for ch in self.chunks:
            o = ch["last_out"]
            for l in ch["taps"]:
                taps[l] = o[f"tap{l}"]
            if ch["last"] in self.taps:
                taps[ch["last"]] = o["y"]
        return np.concatenate([taps[l].numpy()[0, :, 0, :n].T for l in self.taps], axis=1)

    def features(self, n):
        return self._features(n)

    def features_prefill(self, n):
        return self._features(n)

    def feed(self, ids, on_features=None, logits=True):
        """Prompt tokens from any position: prefill calls of the current entry's size (tp() rows) while more than T
        remain, then T-token calls. A block that would cross into the next context entry moves there first and takes
        that entry's size (TPS_LONG=32: a 64-row block at the end of the 64K entry becomes 32 rows in the 96K entry).
        Returns the last token's logits. Only the last block runs the output head (the earlier blocks' logits are
        never read: one head call, about 6 ms on M6, saved per prefill block); logits=False skips it there too and
        returns None (a prompt fed in slices: only the final slice's logits are used)."""
        out, i = None, 0
        while i < len(ids):
            r = len(ids) - i
            if r > self.T and self.fit(self.pos + min(r, self.tp() or 64)) and self.has_prefill():
                blk = ids[i:i + min(r, self.tp())]
                p0 = self.pos
                out = self.prefill_block(blk, logits=logits and i + len(blk) == len(ids))
                if on_features and getattr(on_features, "wants", lambda a, n: True)(p0, len(blk)):
                    on_features(self.features_prefill(len(blk)), np.arange(p0, p0 + len(blk)))
            else:
                blk = ids[i:i + self.T]
                lg = self.call(blk, logits=logits and i + len(blk) == len(ids))
                out = None if lg is None else lg[len(blk) - 1]
                if on_features and getattr(on_features, "wants", lambda a, n: True)(self.pos, len(blk)):
                    on_features(self.features(len(blk)), np.arange(self.pos, self.pos + len(blk)))
                self.accept(len(blk))
            i += len(blk)
        return out


class CoreAIQwenBridge(CoreAIQwen):
    """CoreAIQwen over the Swift bridge (same API and state semantics). Buffers (all IOSurface, numpy views):
    per-call inputs shared by every chunk (inp / pin, written by the host), KV caches + mask (host-written rows),
    DeltaNet states in two sets per chunk (a call reads set `par` and writes set 1 - par, then par flips; curw always
    views the current set), per-chunk per-entry outputs (y, k/v_new, taps; chunk k's y is chunk k+1's x), head logits.
    Bindings are built once per (entry, parity) and rebuilt after a KV resize."""

    kv_seg = 0   # contiguous KV history unless the manifest has kv_seg (set in __init__)

    def __init__(self, ctx=None, ladder=None, root: Path = COREAI_DIR, log=print, kv_cache_dtype="auto",
                 extra_packages=()):
        """extra_packages: (label, path, estimated cold seconds) of other packages the caller loads next (the
        drafter), so the first-load compile guide covers them; load them through self.compile_guide.load."""
        sys.path.insert(0, str(BRIDGE_DIR))
        import coreai_bridge as B
        self.B = B
        soc = SOC.detect_soc()
        self.bonded_compile_mode = SOC.apply(strict=True, log=log, soc=soc)
        self.soc = soc
        import soc_variant  # a build with per-chip function sets: this chip's set (derived once on an M5)
        root = soc_variant.prepare(root, soc.klass, log)
        import ctx_variant  # a build capped for this context, when `forge.py compile --ctx` derived one
        root = ctx_variant.prepare(root, max(ladder) if ladder else None, log, create=False)
        self.root, self.log = root, log
        man = json.loads((root / "manifest.json").read_text())
        self.kv_cache_dtype = cache_format(man, kv_cache_dtype)
        self.kv_cache_formats = cache_formats(man)
        self.keys_t = key_layout(man) == "dim_token"
        self.graph = target_graph(man)
        self.release = model_release(man)
        self.log(release_line(man))
        self.log(graph_line(man, root))
        self.log("KV cache: " + {"fp16": "FP16 K / FP16 V", "v8": "FP16 K / INT8 V + FP16 token/head scales",
                                 "kv8": "INT8 K / INT8 V + FP16 token/head scales"}[self.kv_cache_dtype]
                 + (" | keys stored transposed (head dim x token: no key transposes in attention)" if self.keys_t else ""))
        self.man, self.T, self.P, self.taps = man, man["T"], man["pend"], man["taps"]
        self.TP, self.ptp = man.get("TP", 0), prefill_rows(man)
        self.ladder = sorted(set(ladder or man["ctxs"]) & set(man["ctxs"]))
        self.kvlen = {int(k): v for k, v in man.get("kv_len", {}).items()}
        self.pkvlen = {int(k): v for k, v in man.get("pkv_len", {}).items()}
        self.pctxs = sorted(man.get("pctxs", []))
        self.ctx = ctx or self.ladder[0]
        self.kv_seg = man.get("kv_seg", 0)  # segmented history: one size or a list of sizes, buffers shared by every entry
        if self.kv_seg:
            self.log(f"KV history in segments of {self.kv_seg} rows: a longer context binds more segments, nothing is copied")
        self.c = c = M.cfg()
        self.nkv, self.hd, hid = c["num_key_value_heads"], c["head_dim"], c["hidden_size"]
        nv, dk, dv = (c[k] for k in ("linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"))
        self.cdim = 2 * c["linear_num_key_heads"] * dk + nv * dv
        self.gshapes = {"conv": (self.P + 3, self.cdim), "rec": (nv, dk, dv), "pend": (nv, 3 * self.P + 1, dv)}
        self.chunks = []
        self._shared_models = {}
        t_all = time.time()
        self.compile_guide = G.target_guide(man, root, log=self.log, extra=extra_packages,
                                            mode=int(os.environ.get(MODE_ENV, "0")))
        self.compile_guide.announce()
        for ch in man["chunks"]:
            t0 = time.time()
            aliases = cache_entries(man, ch, self.kv_cache_dtype)
            if ch["file"] in self._shared_models:
                model, physical = self._load(ch["file"], list(aliases.values()), ch.get("compiled"))
            else:
                model, physical = self.compile_guide.load(
                    ch["file"], lambda ch=ch, aliases=aliases: self._load(ch["file"], list(aliases.values()), ch.get("compiled")))
            fns = {canonical: physical[name] for canonical, name in aliases.items()}
            self.chunks.append({"model": model, "fns": fns, "names": dict(aliases), "layers": ch["layers"],
                                "gdn_j": ch["gdn_j"], "att_j": ch["att_j"], "taps": ch["taps"], "last": ch["layers"][1]})
            self.log(f"loaded {ch['file']} ({len(fns)} entries, {time.time() - t0:.0f}s, bridge)")
        self.head_model, hf = self.compile_guide.load(
            man["head"]["file"], lambda: self._load(man["head"]["file"], ["h8"], man["head"].get("compiled")))
        self.head = hf["h8"]
        ck = M.Checkpoint()
        import torch
        self.emb = ck.embed_table()
        import rot1_runtime  # rot1: refuse timing-only builds and an embedding table from another basis
        rot1_runtime.check_build(man, Path(os.path.expanduser(os.environ.get("EMBED_NPY", "~/Models/vq27b/embed_tokens_fp16.npy"))))
        rot = int(c["head_dim"] * c["rope_parameters"]["partial_rotary_factor"])
        self.inv = 1.0 / c["rope_parameters"]["rope_theta"] ** (np.arange(0, rot, 2) / rot)
        # per-call inputs shared by every chunk, in the entries' preferred layouts
        fns0 = self.chunks[0]["fns"]
        v8 = next(f for e, f in fns0.items() if e.startswith("v8_"))
        buf = lambda f, n: (lambda b: (b, b.np))(f.buffer("input", n))  # noqa: E731
        self.inp = {n: buf(v8, n) for n in ("cos", "sin", "conv_sel", "commit", "commit_last", "x")}
        self.inp["hx"] = buf(self.head, "x")
        self.pins = {}  # one input set per prefill size (rows)
        for tp in sorted(set(self.ptp.values())):
            pf = next((f for e, f in fns0.items() if e.startswith(f"p{tp}_")), None)
            if pf is not None:
                self.pins[tp] = {n: buf(pf, n) for n in (
                    "cos", "sin", "conv_sel", "commit", "commit_last", "conv_sel_out", "valid", "x")}
        self.pin = self.pins.get(self.TP, {})
        hl = self.head.outputs["logits"]
        assert hl["shape"][0] == self.T, f"head logits shape {hl['shape']}"
        self.hout = {n: self.head.buffer("output", n) for n in self.head.output_names}
        self.logits = self.hout["logits"].np
        # DeltaNet states: two sets per chunk; outputs per entry
        for ch in self.chunks:
            f = next(f for e, f in ch["fns"].items() if e.startswith("v8_"))
            names = [f"{n}{j}" for j in ch["gdn_j"] for n in ("conv", "rec", "pend")]
            ch["stb"] = [{n: f.buffer("input", n) for n in names} for _ in range(2)]
            ch["stw"] = [{n: b.np for n, b in s.items()} for s in ch["stb"]]
            ch["ob"] = {e: {n: fe.buffer("output", n) for n in fe.output_names if not n.endswith("_out")}
                        for e, fe in ch["fns"].items()}
            ch["ow"] = {e: {n: b.np for n, b in o.items()} for e, o in ch["ob"].items()}
        self.par = 0
        for ch in self.chunks:
            ch["curw"] = ch["stw"][0]
        self._last = None
        self._plans = {}
        self.pos, self.pending, self.hi = 0, 0, 0
        self.stats = {"calls": 0, "resize": []}
        self._alloc_kv(self.ctx, keep=0)
        self.reset(shrink=False)
        self.stats = {"calls": 0, "resize": [], "load_s": time.time() - t_all}

    def _load(self, file: str, entries: list[str], compiled: str | None = None):
        shared = getattr(self, "_shared_models", None)
        if shared is not None and file in shared:
            model = shared[file]
            return model, {e: model.function(e) for e in entries}
        target, path = pick_package(self.root, file, compiled, self.log)
        for attempt in range(2):
            try:
                model = self.B.Model(target, compute="ane")
                if shared is not None:
                    shared[file] = model
                return model, {e: model.function(e) for e in entries}
            except self.B.BridgeError as e:
                if attempt or target != path:
                    raise
                n = _purge(path)
                self.log(f"load of {file} failed ({str(e)[:80]}); purged {n} cache entries, retrying")
                gc.collect()

    def _alloc_kv_seg(self, ctx: int):
        """Segmented history: make sure segments [0, n) exist for every attention layer (new ones from the entry's
        input specs, fresh scales = KV_UNUSED_SCALE) and drop the ones past n (a shrink frees them); existing segments
        are kept as they are, so growing copies nothing."""
        old = getattr(self, "kv", None)
        old_ctx = self.ctx if old is not None else None
        starts = seg_starts(self.kv_seg, self.cap(ctx))
        n = len(starts) - 1
        entry = f"v8_{ctx // 1024}k"
        mode = self.kv_cache_dtype
        kv = old if old is not None else [{} for _ in self.chunks]
        for i, ch in enumerate(self.chunks):
            f = ch["fns"][entry]
            d = kv[i]
            for name in [k for k in d if int(k.rsplit("_", 1)[1]) >= n]:
                del d[name]
            for j in ch["att_j"]:
                for s in KV_INPUTS[mode]:
                    for g in range(n):
                        name = f"{s}{j}_{g}"
                        if name in d:
                            continue
                        b = f.buffer("input", name)
                        S = starts[g + 1] - starts[g]
                        expected = ((self.nkv, S) if s in ("ks", "vs") else
                                    (self.nkv, self.hd, S) if s == "k" and self.keys_t else (self.nkv, S, self.hd))
                        if b.shape != expected:
                            raise ValueError(f"KV segment layout mismatch for {name}: {b.shape}; expected {expected}")
                        if s in ("ks", "vs"):
                            b.np[:] = float(os.environ.get("KV_UNUSED_SCALE", "1"))
                        d[name] = (b, b.np)
        self.kv = kv
        mb = self.chunks[0]["fns"][entry].buffer("input", "mask")
        self.mask = (mb, mb.np)
        self.ctx = ctx
        self._plans = {}
        if old_ctx is not None and old_ctx != ctx:
            self._release_entry(old_ctx)

    def _append(self, i, ow, ch, p0, n):
        if self.kv_seg:
            append_rows_seg(self.kv[i], ow, ch["att_j"], p0, n, self.kv_cache_dtype, self.kv_seg, self.keys_t)
        else:
            append_rows(self.kv[i], ow, ch["att_j"], p0, n, self.kv_cache_dtype, self.keys_t)

    def _alloc_kv(self, ctx: int, keep: int):
        if self.kv_seg:
            return self._alloc_kv_seg(ctx)
        old = getattr(self, "kv", None)
        old_ctx = self.ctx if old is not None else None
        L = self.cap(ctx)
        entry = f"v8_{ctx // 1024}k"
        self.kv = []
        for i, ch in enumerate(self.chunks):
            f = ch["fns"][entry]
            d = {}
            for j in ch["att_j"]:
                mode = self.kv_cache_dtype
                for s in KV_INPUTS[mode]:
                    b = f.buffer("input", f"{s}{j}")
                    expected = ((self.nkv, L) if s in ("ks", "vs") else
                                (self.nkv, self.hd, L) if s == "k" and self.keys_t else (self.nkv, L, self.hd))
                    int8 = (s == "v" and mode in ("v8", "kv8")) or (s == "k" and mode == "kv8")
                    dtype = np.int8 if int8 else f16
                    if b.shape != expected or b.dtype != np.dtype(dtype):
                        raise ValueError(f"KV metadata/layout mismatch for {s}{j}: {b.shape}/{b.dtype}; "
                                         f"expected {expected}/{np.dtype(dtype)}")
                    if s in ("ks", "vs"):  # unfilled positions (masked); KV_UNUSED_SCALE research override
                        b.np[:] = float(os.environ.get("KV_UNUSED_SCALE", "1"))
                    if old is not None and keep:
                        keep_rows(b.np, old[i][f"{s}{j}"][1], keep, s == "k" and self.keys_t)
                    d[f"{s}{j}"] = (b, b.np)
            self.kv.append(d)
        mb = self.chunks[0]["fns"][entry].buffer("input", "mask")
        self.mask = (mb, mb.np)
        self.ctx = ctx
        self._plans = {}
        if old_ctx is not None and old_ctx != ctx:
            self._release_entry(old_ctx)

    def _release_entry(self, ctx: int):
        """Reload the functions of a context entry the runtime has left. A loaded Core AI function keeps the buffers of
        its last call alive until it is released, so the replaced KV caches of every entry visited stayed in memory
        (2x16 Bonsai ladder: footprint 1.06 -> 1.87 -> 3.49 GB from 8K to 32K instead of 1.06 -> 1.46 -> 2.68; for the
        release target at 64K, 8K + 16K + 32K + 48K of stale caches, about 4.9 GB). A reload takes about 1 ms; the
        weights stay loaded, shared by the package's functions. Coming back to this entry costs one slower first call."""
        tag = f"_{ctx // 1024}k"
        # all released before any is reloaded: a function loaded again while its old object is alive comes back as the
        # same Core AI function, buffers of its last call included (measured: 1.87 GB kept instead of 1.46)
        left = [(ch, e) for ch in self.chunks if "names" in ch for e in ch["fns"] if e.endswith(tag)]
        for ch, e in left:
            del ch["fns"][e]
        gc.collect()
        for ch, e in left:
            ch["fns"][e] = ch["model"].function(ch["names"][e])

    def _plan(self, entry: str):
        """(chunks plan, head plan, chunks + head plan) for the current parity."""
        key = (entry, self.par)
        if key not in self._plans:
            B, prefill = self.B, entry.startswith("p")       # p<rows>_<ctx>k prefill, v8_<ctx>k verify
            d = self.pins[int(entry[1:entry.index("_")])] if prefill else self.inp
            shared = {n: v[0] for n, v in d.items() if n not in ("x", "hx")}
            shared["mask"] = self.mask[0]
            x, bs = d["x"][0], []
            for i, ch in enumerate(self.chunks):
                f = ch["fns"][entry]
                cur, nxt = ch["stb"][self.par], ch["stb"][1 - self.par]
                ins = {n: b for n, b in shared.items() if n in f.inputs}
                ins.update({"x": x, **cur, **{n: v[0] for n, v in self.kv[i].items() if n in f.inputs}})
                outs = {**ch["ob"][entry], **{f"{n}_out": b for n, b in nxt.items()}}
                bs.append(f.bind(ins, outs))
                x = ch["ob"][entry]["y"]
            hb = self.head.bind({"x": self.inp["hx"][0] if prefill else x}, self.hout)
            self._plans[key] = (B.Plan(bs), B.Plan([hb]), B.Plan(bs + [hb]))
        return self._plans[key]

    def _flip(self):
        self.par ^= 1
        for ch in self.chunks:
            ch["curw"] = ch["stw"][self.par]

    def reset(self, shrink=True):
        for ch in self.chunks:
            for w in ch["curw"].values():
                w[:] = 0
        self.pos, self.pending = 0, 0
        if shrink and self.ctx != self.ladder[0]:
            self.resize(self.ladder[0])

    def call(self, ids, logits=True):
        T, n, p0 = self.T, len(ids), self.pos
        assert 0 < n <= T
        if not self.fit(p0 + n):
            raise ValueError(f"{p0 + n} positions exceed the largest context {self.cap(self.ladder[-1])}")
        d = self.inp
        xw = d["x"][1]
        xw[:] = 0
        xw[0, :, 0, :n] = self.emb[ids].T
        self._common(d, p0, n, T)
        entry = f"v8_{self.ctx // 1024}k"
        self._plan(entry)[2 if logits else 0].run()   # chunks + head, or the chunks only
        self._flip()
        self._last = entry
        self.stats["calls"] += 1
        self._n, self._prefill = n, False
        return np.array(self.logits[:n]) if logits else None

    def accept(self, k: int):
        assert 0 <= k <= self._n
        if k:
            for i, ch in enumerate(self.chunks):
                self._append(i, ch["ow"][self._last], ch, self.pos, k)
        self.pending, self.pos = k, self.pos + k
        self.hi = max(self.hi, self.pos)

    def prefill_block(self, ids, logits=True):
        n, p0 = len(ids), self.pos
        if not self.fit(p0 + n):
            raise ValueError(f"{p0 + n} positions exceed the largest context {self.ladder[-1]}")
        TP = self.tp()
        assert 0 < n <= TP, (n, TP)
        entry = f"p{TP}_{self.ctx // 1024}k"
        if entry not in self.chunks[0]["fns"]:
            raise ValueError(f"no prefill entry {entry}")
        d = self.pins[TP]
        xw = d["x"][1]
        xw[:] = 0
        xw[0, :, 0, :n] = self.emb[ids].T
        self._common(d, p0, n, TP)
        so = d["conv_sel_out"][1]
        so[:] = 0
        so[np.arange(3), n + np.arange(3)] = 1
        d["valid"][1][:] = 0
        d["valid"][1][0, :n, 0] = 1
        chunks, head, _ = self._plan(entry)
        chunks.run()
        self._flip()
        if logits:  # the head (about 6 ms on M6) only when the caller reads this block's logits
            hx = self.inp["hx"][1]
            hx[:] = 0
            hx[0, :, 0, 0] = self.chunks[-1]["ow"][entry]["y"][0, :, 0, n - 1]
            head.run()
        for i, ch in enumerate(self.chunks):
            self._append(i, ch["ow"][entry], ch, p0, n)
        self._last = entry
        self.pending, self.pos, self._nP = 0, p0 + n, n
        self.hi = max(self.hi, self.pos)
        self.stats["calls"] += 1
        self._prefill = True
        return np.array(self.logits[0]) if logits else None

    def _features(self, n):
        taps = {}
        for ch in self.chunks:
            ow = ch["ow"][self._last]
            for l in ch["taps"]:
                taps[l] = ow[f"tap{l}"]
            if ch["last"] in self.taps:
                taps[ch["last"]] = ow["y"]
        return np.concatenate([taps[l][0, :, 0, :n].T for l in self.taps], axis=1)


CoreAIQwenPy = CoreAIQwen
if use_bridge():
    CoreAIQwen = CoreAIQwenBridge  # noqa: F811


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(M.MODEL))
    m = CoreAIQwen()
    text = sys.argv[1] if len(sys.argv) > 1 else "The Apple Neural Engine is"
    ids = tok.encode(text, add_special_tokens=False)
    t0 = time.time()
    logits = m.feed(ids)
    t1 = time.time()
    out = []
    for _ in range(32):
        t = int(np.argmax(logits))
        out.append(t)
        logits = m.step(t)
    print(text + tok.decode(out))
    print(f"prefill {len(ids)} tok {1e3 * (t1 - t0):.0f} ms; decode {32 / (time.time() - t1):.1f} tok/s")
