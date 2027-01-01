#!/usr/bin/env python3
"""Parallel CoreAI builder + Mode-2 ANE specializer/auditor for SkyCUA-27B (3-bit VQ).

Builds all 16 chunks (4 layers each, v8_8k + p64_8k, SKYCUA_QTAP=1) + head_T8 in parallel
workers, writes an exact Forge `manifest.json`, then specializes every `.aimodel` into
`AIModelCache` under `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` and audits every cached
`manifest.plist` with `verify_ane_manifest.py` (100% fullyPlacedOnANE + noGPUActivity).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")

COREAI_DIR = Path(__file__).resolve().parent
FORGE_ROOT = COREAI_DIR.parent
SCRIPTS_DIR = FORGE_ROOT / "scripts"
BRIDGE_DIR = COREAI_DIR / "swift_bridge"

for p in (str(COREAI_DIR), str(SCRIPTS_DIR), str(BRIDGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

BPY = "/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python"
RUNTIME_PY = "/Users/anemll/SourceRelease/GITHUB/ML_playground/SkyCUA/.venv/bin/python"


def run_build_task(args_list: list[str], env: dict[str, str], label: str) -> dict:
    t0 = time.time()
    cmd = [BPY, "-u", str(COREAI_DIR / "qwen38_coreai_build.py"), *args_list]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-30:])
        raise RuntimeError(f"[{label}] failed rc={proc.returncode}:\n{tail}")
    # Last JSON line from stdout is the exact info dict printed by build_chunk / build_head
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            info = json.loads(line)
            print(f"[BUILD OK] {label}: {info.get('file')} ({info.get('mb')} MB) in {time.time() - t0:.0f}s", flush=True)
            return info
    raise RuntimeError(f"[{label}] did not emit JSON metadata")


def specialize_and_audit(out_dir: Path, filename: str, expected_fns: int) -> None:
    """Specialize `.aimodel` using RUNTIME_PY (so AIModelCache key matches skycua_ane_eval.py!)
    under MPSGRAPH_ANE_BONDED_COMPILE_MODE=2, and strictly audit cached manifest.plist."""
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
# Purge any stale non-mode-2 cache entry before specializing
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/export/release_vq3pA_skycua"))
    ap.add_argument("--model-dir", type=Path, default=Path("/Volumes/SSD4TB/Qwen3.8-27B"))
    ap.add_argument("--out-root", type=Path, default=Path("/Volumes/SSD4TB/skycua-forge/coreai"))
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv-cache-dtype", default="v8", choices=("v8", "fp16", "kv8"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-audit", action="store_true")
    args = ap.parse_args()

    suffix = "_kvv8" if args.kv_cache_dtype == "v8" else ("_kv8" if args.kv_cache_dtype == "kv8" else "")
    out_dir = args.out_root / (args.export_dir.name + suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    existing_chunks = {c["file"]: c for c in man.get("chunks", [])}

    env = {
        **os.environ,
        "MPSGRAPH_ANE_BONDED_COMPILE_MODE": "2",
        "SKYCUA_QTAP": "1",
        "MODEL": str(args.model_dir),
        "EXPORT_DIR": str(args.export_dir),
        "OUT": str(args.out_root),
    }

    plan = [f"{i}-{i+3}" for i in range(0, 64, 4)]
    tasks = []
    for rng in plan:
        a_l, b_l = (int(x) for x in rng.split("-"))
        fname = f"chunk_L{a_l:02d}-{b_l:02d}.aimodel"
        if fname in existing_chunks and (out_dir / fname).exists():
            print(f"[SKIP] {fname} already built", flush=True)
            continue
        tasks.append((
            fname,
            ["chunk", rng, "--ctx", str(args.ctx), "--pctx", str(args.ctx), "--kv-cache-dtype", args.kv_cache_dtype],
            f"chunk {rng}",
        ))

    need_head = not ("head" in man and (out_dir / "head_T8.aimodel").exists())
    if need_head:
        tasks.append(("head_T8.aimodel", ["head", "--kv-cache-dtype", args.kv_cache_dtype], "head_T8"))

    t_start = time.time()
    print(f"Building {len(tasks)} CoreAI packages into {out_dir} with {args.workers} parallel workers...", flush=True)

    head_info = man.get("head")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_build_task, argv, env, label): (fname, label) for fname, argv, label in tasks}
        for fut in as_completed(futs):
            fname, label = futs[fut]
            info = fut.result()
            if fname == "head_T8.aimodel":
                head_info = info
            else:
                info["entries_ctx"] = [[args.ctx], [args.ctx]]
                existing_chunks[fname] = info
            # Incrementally persist manifest.json
            man.update({
                "version": "coreai1",
                "T": 8,
                "TP": 64,
                "ptp": {str(args.ctx): 64},
                "pend": 8,
                "taps": [5, 19, 33, 47, 61],
                "ctxs": [args.ctx],
                "pctxs": [args.ctx],
                "kv_len": {str(args.ctx): args.ctx},
                "pkv_len": {str(args.ctx): args.ctx},
                "export": str(args.export_dir),
                "skycua_qtap": True,
                "kv_cache": {
                    "format": args.kv_cache_dtype,
                    "keys": "int8" if args.kv_cache_dtype == "kv8" else "float16",
                    "values": "int8" if args.kv_cache_dtype in ("v8", "kv8") else "float16",
                    "scales": "float16" if args.kv_cache_dtype in ("v8", "kv8") else None,
                    "scale_granularity": "token_head" if args.kv_cache_dtype in ("v8", "kv8") else None,
                    "stable_attention": args.kv_cache_dtype in ("v8", "kv8"),
                },
                "chunks": sorted(existing_chunks.values(), key=lambda c: c["layers"][0]),
            })
            if head_info is not None:
                man["head"] = head_info
            man_path.write_text(json.dumps(man, indent=1) + "\n")
            free_gb = shutil.disk_usage(out_dir).free / 2**30
            print(f"   progress: {len(existing_chunks)}/16 chunks, head={'yes' if head_info else 'no'}, SSD free={free_gb:.1f} GiB", flush=True)

    print(f"\nAll 16 chunks + head_T8 built in {(time.time() - t_start)/60:.1f} min -> {man_path}", flush=True)

    if not args.skip_audit:
        print("\n=== Specializing & Mode-2 Auditing All 17 Packages on M6 ANE ===", flush=True)
        t_aud = time.time()
        for ch in man["chunks"]:
            specialize_and_audit(out_dir, ch["file"], len(ch["entries"]))
        specialize_and_audit(out_dir, man["head"]["file"], 1)
        print(f"\n=== ALL 17 PACKAGES SPECIALIZED & MODE-2 AUDITED (100% ANE) in {(time.time() - t_aud)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
