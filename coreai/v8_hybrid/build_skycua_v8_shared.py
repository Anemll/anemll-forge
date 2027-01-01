#!/usr/bin/env python3
"""Build shared-weights V8 Hybrid (ANE FFN + zero-copy HWX GPU Mixers) CoreAI packages for SkyCUA-27B.

Each 4-layer `.aimodel` holds ONE weight copy shared across:
  - `v8_8k`:    8-row decode/verify (SKYCUA_QTAP=1) for ANE causal text writer AND exposing
                all mixer LUT weights in `model.hwx` for zero-copy Metal GPU mapping
  - `ffn_L<i>`:  64-row chunked FFN (`V8_SPLIT=8192,9216`, with SkyCUA MLP lr_a/lr_b)
  - `ffn2_L<i>`: 128-row paired FFN (`(xa, xb) -> (ya, yb)`) for pipelined ANE+GPU prefill

Specializes every package under `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` and audits every cached
`manifest.plist` via `verify_ane_manifest.py` (9/9 functions `mps.fullyPlacedOnANE + noGPUActivity`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")

V8_DIR = Path(__file__).resolve().parent
COREAI_DIR = V8_DIR.parent
FORGE_ROOT = COREAI_DIR.parent
SCRIPTS_DIR = FORGE_ROOT / "scripts"
BRIDGE_DIR = COREAI_DIR / "swift_bridge"

BPY = "/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python"
RUNTIME_PY = "/Users/anemll/SourceRelease/GITHUB/ML_playground/SkyCUA/.venv/bin/python"
HYBRID_V8 = Path("/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-hybrid/research/v8_prefill/v8")


def build_one_chunk(out_dir: Path, l0: int, l1: int, ctx: int, kv_dtype: str, split_sizes: list[int]) -> dict:
    """Invoked inside BPY subprocess to export one 4-layer shared-weight `.aimodel`."""
    import numpy as np
    import torch
    import torch.nn as nn

    sys.path[:0] = [str(COREAI_DIR), str(SCRIPTS_DIR)]
    import qwen38_coreai_build as B
    import qwen38_ane_model as M

    # ChunkMLP with SkyCUA MLP lr_a/lr_b support (exact mirror of v8/chunkmlp.py)
    I = B.CFG["intermediate_size"]

    def sub(W, key, rows=None, cols=None):
        lut, idx = W[f"{key}/lut"], W[f"{key}/idx"]
        cd = lut.shape[1]
        d = {f"{key}/lut": lut}
        if rows is not None:
            d[f"{key}/idx"] = np.ascontiguousarray(idx[rows[0] // cd : rows[1] // cd])
            if f"{key}/scale" in W:
                d[f"{key}/scale"] = np.ascontiguousarray(W[f"{key}/scale"].reshape(-1)[rows[0] : rows[1]])
        else:
            d[f"{key}/idx"] = np.ascontiguousarray(idx[:, cols[0] : cols[1]])
            if f"{key}/scale" in W:
                d[f"{key}/scale"] = W[f"{key}/scale"]
        return B.QConv(d, key)

    def _conv(w):
        w = np.ascontiguousarray(np.asarray(w, np.float16))
        c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
        c.weight = nn.Parameter(torch.from_numpy(w).view(w.shape[0], w.shape[1], 1, 1), requires_grad=False)
        return c

    class ChunkMLP(nn.Module):
        def __init__(self, W, layer, sizes):
            super().__init__()
            self.__dict__["L"] = layer
            i = layer.i
            bounds, c = [], 0
            for s in sizes:
                bounds.append((c, c + s))
                c += s
            assert c == I and all(s % 1024 == 0 for s in sizes)
            k = lambda m: f"{i}/mlp.{m}_proj.weight"
            self.lr = all(f"{k(m)}/lr_a" in W for m in ("gate", "up", "down"))
            if self.lr:
                self.lgb, self.lub = _conv(W[f"{k('gate')}/lr_b"]), _conv(W[f"{k('up')}/lr_b"])
                self.lga = nn.ModuleList(_conv(W[f"{k('gate')}/lr_a"][b0:b1]) for b0, b1 in bounds)
                self.lua = nn.ModuleList(_conv(W[f"{k('up')}/lr_a"][b0:b1]) for b0, b1 in bounds)
                self.ldb = nn.ModuleList(_conv(W[f"{k('down')}/lr_b"][:, b0:b1]) for b0, b1 in bounds)
                self.lda = _conv(W[f"{k('down')}/lr_a"])
            self.g = nn.ModuleList(sub(W, k("gate"), rows=b) for b in bounds)
            self.u = nn.ModuleList(sub(W, k("up"), rows=b) for b in bounds)
            self.d = nn.ModuleList(sub(W, k("down"), cols=b) for b in bounds)
            self.h = nn.ModuleList()
            for b0, b1 in bounds:
                if layer.rmid is None:
                    self.h.append(nn.Identity())
                    continue
                w = layer.rmid.conv.weight[b0:b1]
                conv = nn.Conv2d(b1 - b0, b1 - b0, 1, groups=(b1 - b0) // 1024, bias=False)
                conv.weight = nn.Parameter(w.clone(), requires_grad=False)
                self.h.append(conv)

        def forward(self, x):
            L = self.L
            h = B.rms_hidden(x, L.ln2)
            h = L.rin(h) if L.rin is not None else h
            y = None
            if not self.lr:
                for g, u, hd, d in zip(self.g, self.u, self.h, self.d):
                    p = d(hd(B.silu(g(h), B.MLP_SILU) * u(h)))
                    y = p if y is None else y + p
                return x + y
            tg, tu, td = self.lgb(h), self.lub(h), None
            for g, u, hd, d, ga, ua, db in zip(self.g, self.u, self.h, self.d, self.lga, self.lua, self.ldb):
                a = hd(B.silu(g(h) + ga(tg), B.MLP_SILU) * (u(h) + ua(tu)))
                p, t = d(a), db(a)
                y = p if y is None else y + p
                td = t if td is None else td + t
            return x + (y + self.lda(td))

    class Ffn(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer, self.T = layer, 64

        def example(self):
            return (torch.randn(1, B.hid, 1, 64, dtype=torch.float16) * 0.3,)

        def forward(self, x):
            return self.layer.cmlp(x)

    class Ffn2(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer, self.T = layer, 64

        def example(self):
            return tuple(torch.randn(1, B.hid, 1, 64, dtype=torch.float16) * 0.3 for _ in range(2))

        def forward(self, xa, xb):
            return self.layer.cmlp(xa), self.layer.cmlp(xb)

    t0 = time.time()
    B.KV_CACHE_DTYPE = kv_dtype
    B.STABLE_ATTN = kv_dtype in ("v8", "kv8")
    B.OUT = out_dir
    layers = list(range(l0, l1 + 1))
    ck = M.Checkpoint()
    B.KNOWN_LUTS.clear()
    W = {}
    for i in layers:
        W.update(B.layer_arrays(ck, i))
    mods = nn.ModuleList(B.LayerW(W, i) for i in layers).eval().to(torch.float16)
    for m in mods:
        m.cmlp = ChunkMLP(W, m, split_sizes).eval().to(torch.float16)
        object.__setattr__(m, "mlp", m.cmlp)
        m.gate = m.up = m.down = m.rmid = None
    del W
    gc.collect()

    e_v8 = B.Entry(mods, ctx, 8, kv_cache_dtype=kv_dtype)
    entries = [(f"v8_{ctx // 1024}k", e_v8, e_v8.input_names(), e_v8.output_names())]
    for m in mods:
        entries.append((f"ffn_L{m.i}", Ffn(m).eval(), ["x"], ["y"]))
        entries.append((f"ffn2_L{m.i}", Ffn2(m).eval(), ["xa", "xb"], ["ya", "yb"]))

    fname = f"chunk_L{l0:02d}-{l1:02d}.aimodel"
    mb = B.save_program(entries, out_dir / fname)
    info = {
        "file": fname,
        "layers": [l0, l1],
        "entries": [x[0] for x in entries],
        "gdn_j": e_v8.gdn_j,
        "att_j": e_v8.att_j,
        "taps": e_v8.taps,
        "mb": round(mb),
        "split": split_sizes,
        "entries_ctx": [[ctx], []],
        "numerics": {
            "SILU": B.SILU,
            "MLP_SILU": B.MLP_SILU,
            "GDN_SQ": B.GDN_SQ,
            "GDN_SV": B.GDN_SV,
            "MLP_DS": B.MLP_DS,
            "GDN_FAST": B.GDN_FAST,
            "ATT_BLOCK": B.ATT_BLOCK,
            "V8_SPLIT": split_sizes,
        },
    }
    print(f"BUILT {fname} ({len(entries)} entries, {mb:.0f} MB) in {time.time() - t0:.0f}s", flush=True)
    print(json.dumps(info), flush=True)
    return info


def run_worker(out_dir: Path, l0: int, l1: int, ctx: int, kv_dtype: str, split: str, env: dict[str, str]) -> dict:
    t0 = time.time()
    cmd = [
        BPY, "-u", str(Path(__file__).resolve()),
        "--worker", "--out-dir", str(out_dir),
        "--l0", str(l0), "--l1", str(l1),
        "--ctx", str(ctx), "--kv-cache-dtype", kv_dtype, "--split", split,
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-30:])
        raise RuntimeError(f"[chunk {l0}-{l1}] failed rc={proc.returncode}:\n{tail}")
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            info = json.loads(line)
            print(f"[BUILD OK] chunk {l0:02d}-{l1:02d}: {info['file']} ({info['mb']} MB, {len(info['entries'])} entries) in {time.time() - t0:.0f}s", flush=True)
            return info
    raise RuntimeError(f"[chunk {l0}-{l1}] missing JSON output")


def specialize_and_audit(out_dir: Path, filename: str, expected_fns: int) -> None:
    t0 = time.time()
    bridge_lib = BRIDGE_DIR / "libcoreai_bridge.dylib"
    if not bridge_lib.exists():
        bridge_lib = FORGE_ROOT.parent / "anemll-forge" / "coreai" / "swift_bridge" / "libcoreai_bridge.dylib"
    code = f"""
import os, sys, shutil
from pathlib import Path
os.environ['MPSGRAPH_ANE_BONDED_COMPILE_MODE'] = '2'
os.environ['COREAI_BRIDGE_LIB'] = {str(bridge_lib)!r}
sys.path.insert(0, {str(BRIDGE_DIR)!r})
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
sys.path.insert(0, {str(COREAI_DIR)!r})
import coreai_bridge as B
import coreai_compile_guide as G
from verify_ane_manifest import verify_manifest

pkg = Path({str(out_dir / filename)!r})
d = G.cache_dir(pkg)
if d and d.exists():
    for mf in list(d.rglob('manifest.plist')):
        txt = mf.read_text(errors='ignore')
        if '"aneBondedCompileMode" : 0' in txt or '"aneBondedCompileMode" : 1' in txt:
            shutil.rmtree(mf.parents[4], ignore_errors=True)

m = B.Model(pkg, compute='ane')
assert len(m.function_names) == {expected_fns}, f'Expected {expected_fns} fns, got {{m.function_names}}'
d = G.cache_dir(pkg)
mfs = list(d.rglob('manifest.plist')) if d else []
assert mfs, f'No cached manifest.plist in {{d}}'
for mf in mfs:
    fns, cnt = verify_manifest(mf, 'h18g', {expected_fns})
print(f'VERIFIED {{pkg.name}}: {{fns}}/{expected_fns} ANE fns, {{cnt}} Mode-2 fields')
"""
    env = {**os.environ, "MPSGRAPH_ANE_BONDED_COMPILE_MODE": "2"}
    proc = subprocess.run([RUNTIME_PY, "-c", code], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-25:])
        raise RuntimeError(f"[AUDIT FAIL] {filename}:\n{tail}")
    for line in proc.stdout.splitlines():
        if line.startswith("VERIFIED "):
            print(f"[ANE OK] {line} ({time.time() - t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--l0", type=int, default=0)
    ap.add_argument("--l1", type=int, default=3)
    ap.add_argument("--export-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/export/release_vq3pA_skycua"))
    ap.add_argument("--model-dir", type=Path, default=Path("/Volumes/SSD4TB/Qwen3.8-27B"))
    ap.add_argument("--out-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai/release_vq3pA_skycua_v8"))
    ap.add_argument("--head-src", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai/release_vq3pA_skycua_kvv8/head_T8.aimodel"))
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv-cache-dtype", default="v8", choices=("v8", "fp16", "kv8"))
    ap.add_argument("--split", default="8192,9216")
    ap.add_argument("--chunks", default="0-15", help="Chunk index range a-b (default 0-15)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-audit", action="store_true")
    args = ap.parse_args()

    split_sizes = [int(x) for x in args.split.split(",") if x.strip()]
    if args.worker:
        build_one_chunk(args.out_dir, args.l0, args.l1, args.ctx, args.kv_cache_dtype, split_sizes)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    man_path = args.out_dir / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    existing = {c["file"]: c for c in man.get("chunks", [])}

    # Symlink head_T8.aimodel from existing SkyCUA build (identical weights, saves 636 MB!)
    head_dst = args.out_dir / "head_T8.aimodel"
    if not head_dst.exists() and args.head_src.exists():
        head_dst.symlink_to(args.head_src)

    env = {
        **os.environ,
        "MPSGRAPH_ANE_BONDED_COMPILE_MODE": "2",
        "SKYCUA_QTAP": "1",
        "MODEL": str(args.model_dir),
        "EXPORT_DIR": str(args.export_dir),
        "OUT": str(args.out_dir.parent),
    }

    c0, c1 = (int(x) for x in args.chunks.split("-"))
    todo = []
    for ci in range(c0, c1 + 1):
        l0, l1 = 4 * ci, 4 * ci + 3
        fname = f"chunk_L{l0:02d}-{l1:02d}.aimodel"
        if fname in existing and (args.out_dir / fname).exists():
            print(f"[SKIP] {fname} already built", flush=True)
            continue
        todo.append((l0, l1))

    t_start = time.time()
    print(f"Building {len(todo)} shared-weight V8 SkyCUA chunks into {args.out_dir} ({args.workers} workers)...", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_worker, args.out_dir, l0, l1, args.ctx, args.kv_cache_dtype, args.split, env): (l0, l1) for l0, l1 in todo}
        for fut in as_completed(futs):
            info = fut.result()
            existing[info["file"]] = info
            man.update({
                "version": "coreai1",
                "T": 8,
                "TP": 0,
                "ptp": {},
                "pend": 8,
                "taps": [5, 19, 33, 47, 61],
                "ctxs": [args.ctx],
                "pctxs": [],
                "kv_len": {str(args.ctx): args.ctx},
                "pkv_len": {},
                "export": str(args.export_dir),
                "skycua_qtap": True,
                "v8_shared": True,
                "v8_split": split_sizes,
                "kv_cache": {
                    "format": args.kv_cache_dtype,
                    "keys": "int8" if args.kv_cache_dtype == "kv8" else "float16",
                    "values": "int8" if args.kv_cache_dtype in ("v8", "kv8") else "float16",
                    "scales": "float16" if args.kv_cache_dtype in ("v8", "kv8") else None,
                    "scale_granularity": "token_head" if args.kv_cache_dtype in ("v8", "kv8") else None,
                    "stable_attention": args.kv_cache_dtype in ("v8", "kv8"),
                },
                "chunks": sorted(existing.values(), key=lambda c: c["layers"][0]),
                "head": {"file": "head_T8.aimodel", "mb": 636},
            })
            man_path.write_text(json.dumps(man, indent=1) + "\n")
            free_gb = shutil.disk_usage(args.out_dir).free / 2**30
            print(f"   progress: {len(existing)}/16 chunks, SSD free={free_gb:.1f} GiB", flush=True)

    print(f"\nShared-weight V8 chunks built in {(time.time() - t_start)/60:.1f} min -> {man_path}", flush=True)

    if not args.skip_audit:
        print("\n=== Specializing & Mode-2 Auditing All Shared-Weight V8 Packages on M6 ANE ===", flush=True)
        t_aud = time.time()
        for ch in man["chunks"]:
            specialize_and_audit(args.out_dir, ch["file"], len(ch["entries"]))
        print(f"\n=== ALL {len(man['chunks'])} SHARED-WEIGHT PACKAGES VERIFIED (100% ANE, MODE 2) in {(time.time() - t_aud)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
