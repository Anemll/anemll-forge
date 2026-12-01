#!/usr/bin/env python3
"""Stage self-contained Pure-ANE Hugging Face release bundles for Ternary-Bonsai-2.5-27B (64K and 96K).

Derives clean Pure-ANE Core AI chunk packages (keeping all g0_/g1_ ANE entries up to --ctx, including
rung-sliced v8s/t8s entries, and dropping unused V8 GPU/DecSplit entries) via coreai/strip_functions.py,
sanitizes manifest and drafter metadata to portable relative paths, writes PrismML/Qwen/ProCreations
provenance and release documentation, and runs hf_release release-manifest + verify.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "coreai"))

import ctx_variant  # noqa: E402
import hf_release  # noqa: E402
import strip_functions  # noqa: E402

UPSTREAM_BONSAI_ID = "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit"
UPSTREAM_BONSAI_REV = "aa432fd0e17612f6684e728d4d3c42b6656bcabb"
MODEL_EXPORT_NAME = "bonsai25_g4_8_loftq400_s260"
MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "embed_tokens_fp16.npy",
)


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False, ignore=shutil.ignore_patterns(".DS_Store"))


def sanitize_manifest(src_man: dict, cap: int) -> dict:
    """Create a clean Pure-ANE manifest up to `cap` with portable relative paths only."""
    m = ctx_variant.capped_manifest(src_man, cap)
    m.pop("derived_ctx", None)
    m.pop("v8_shared", None)
    m.pop("dec8", None)
    m["export"] = MODEL_EXPORT_NAME
    m["head"] = {"file": Path(src_man["head"]["file"]).name}
    for ch in m["chunks"]:
        ch.pop("dec8", None)
        ch.pop("compiled", None)
        ch["file"] = Path(ch["file"]).name
    return m


def build_bonsai_source(pack_dir: Path) -> dict:
    src_manifest = json.loads((pack_dir / "source_manifest.json").read_text())
    return {
        "upstream_model": {
            "id": UPSTREAM_BONSAI_ID,
            "revision": UPSTREAM_BONSAI_REV,
            "url": f"https://huggingface.co/{UPSTREAM_BONSAI_ID}/tree/{UPSTREAM_BONSAI_REV}",
            "license": "apache-2.0",
            "base_architecture": "Qwen/Qwen3.8-27B",
        },
        "conversion": {
            "export_id": MODEL_EXPORT_NAME,
            "recipe": "G4-8 LoftQ 2x16 VQ + 400 rank-32 LoRA + 8K-96K long-context QAT continuation (step 260)",
            "effective_ane_bpw": 2.1528,
            "ane_weights_gib": 6.422,
            "kv_cache": "kv8 (INT8 keys + INT8 values, per-token/head FP16 scales)",
            "att_int8mm": "",
        },
        "verified_quality": {
            "prep_parity": "401/401 matrices bit-exact (worst dense rel err 3.72e-05, head 4.69e-06)",
            "m6_ane_kl_ev_40023pos": {"mean_kl": 0.005120, "median_kl": 0.001087, "p99_kl": 0.04698, "top1_pct": 97.08},
            "m6_ane_24k_replay_kl": 1.1790,
            "m6_ane_71k_needle": "PASS",
            "m6_ane_prism_benchmarks": {
                "bfcl_v3_500": "82.80% (414/500; 83.64% excl. 5 harness 400s)",
                "ifeval_541_nothink": "4-avg 82.01% (P-strict 77.26%, I-strict 83.93%, P-loose 80.41%, I-loose 86.45%)",
                "aime25_26_60_cap12k": "83.33% (50/60; 28/28=100.0% when finished under 12.2K cap)",
                "mmlu_redux_1000_nothink": "77.50% raw at max_tokens=384; 88.27% (775/878) when not truncated",
                "livecodebench_v6_89_cap6k": "68.54% (61/89; Easy 26/26=100.0%; 38/39=97.4% when finished under 6.1K cap)",
            },
        },
        "source_pack_summary": {
            "file_count": src_manifest.get("file_count"),
            "total_bytes": src_manifest.get("total_bytes"),
            "hadamard_block_size": src_manifest.get("hadamard_block_size"),
            "hadamard_sign_mode": src_manifest.get("hadamard_sign_mode"),
        },
    }


def build_drafter_source(drafter_pkg_name: str) -> dict:
    return {
        "upstream_model": {
            "id": "ProCreations/Ternary-Bonsai-2-27B-DFlash2",
            "revision": "4cfb6ad03268fed0f60ca96c1a659c0b1c77e50b",
            "license": "apache-2.0",
            "url": "https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2/tree/4cfb6ad03268fed0f60ca96c1a659c0b1c77e50b",
        },
        "adaptation": {
            "session": "G4-9 Bonsai 2.5 G4-8-matched DFlash2 re-distillation (B=8, SA32 + <think>)",
            "quantization": "m6_all3_gptq (2x64 + pcs, INT8 conv, 686 MiB body-only shared target head_T8, MASK_SCALE=1.0)",
            "target_export": MODEL_EXPORT_NAME,
            "head_export": None,
            "head_normw": "head_normw_fp16.npy (G4-8 step 260 final_norm gain)",
            "model": drafter_pkg_name,
            "taps": [5, 19, 33, 47, 61],
            "block_rows": 8,
            "proposals_per_cycle": 7,
        },
    }


def build_readme(ctx_k: int, repo_name: str, drafter_pkg_name: str) -> str:
    target_ram = "M6 16 GB+ (8K-32K comfortable; 64K peaks at ~15.55 GiB; use `forge.py compile --ctx 32K` for extra headroom on 16 GB)" if ctx_k <= 64 else "M6 24 GB / 32 GB+"
    ctxs_str = "8K, 16K, 32K, 64K" if ctx_k == 64 else "8K, 16K, 32K, 64K, 96K"
    compile_s = "15m55s (8 stripped chunks, 40 functions/chunk)" if ctx_k == 64 else "19m27s (8 stripped chunks, 44 functions/chunk)"
    mem_row = (
        "| **64K Pure-ANE (this bundle)** | `15m55s` | `57.5 tok/s` (8K) | `202.3 tok/s` (`56,081`-tok needle PASS) | `1.54 -> 3.31 GiB` | `~10.6 -> ~12.2 GiB` | `~12.1 -> ~15.55 GiB` |"
        if ctx_k == 64 else
        "| **96K Pure-ANE (this bundle)** | `19m27s` | `57.5 tok/s` (8K) | `175.6 tok/s` (`72,397`-tok needle PASS) | `1.54 -> 4.46 GiB` | `~10.6 -> ~15.7 GiB` | `~12.1 -> ~20.1 GiB` |"
    )
    return f"""---
license: apache-2.0
base_model:
  - prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: anemll-forge
tags:
  - apple-neural-engine
  - coreai
  - anemll
  - speculative-decoding
  - dflash2
  - bonsai-2.5
  - 2-bit
---

# {repo_name} (Pure-ANE {ctx_k}K)

Pure Apple Neural Engine (Core AI) conversion of **[prism-ml/Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit)** (`G4-8` `2x16` VQ + `400` rank-32 LoRA + 8K-96K long-context QAT continuation, **`2.15 bpw`** ANE weights), paired with a body-only **G4-9 Bonsai-2.5 DFlash2** speculative drafter (`{drafter_pkg_name}`, `m6_all3_gptq` `686 MiB`, sharing the target `head_T8.aimodel`).

- **Target hardware:** Apple **M6** (`{target_ram}`, macOS 27+, Core AI bonded compile mode 2).
- **Execution mode:** **100% Pure ANE** (`0 B` GPU memory required; no special `com.apple.aned` permissions required).
- **Context ladder:** **{ctxs_str}** (`kv8` INT8 keys + INT8 values, plus rung-sliced `24K/40K/48K/56K` decode entries).
- **Cold ANE compile (M6):** `{compile_s}`; warm load `~2.6s`.
- **Bundle size:** `9.82 GiB` (`6.42 GiB` target chunks + `0.31 GiB` `head_T8` + `0.67 GiB` G4-9 `m6_all3_gptq` body-only drafter + `0.24 GiB` selector + `2.4 GiB` FP16 host embedding).

## Measured M6 Pure-ANE Performance & Memory

| Bundle | Cold Compile | Short Decode (8K) | Long-Context Prefill & Needle | Process Footprint | ANE Wired Delta | Est. Total RAM |
|---|---:|---:|---|---:|---:|---:|
{mem_row}

## Verified M6 ANE Quality (G4-8 Step 260)

| Metric | Result | Notes |
|---|---:|---|
| Prep matrix parity | **401/401 bit-exact** | Worst dense rel err `3.72e-05`, `lm_head` `4.69e-06` |
| Gate 1 (`ev_`, 40,023 pos) | **KL `0.005120`** | Median `0.001087`, p99 `0.04698`, top-1 **`97.08%`** |
| Gate 2 (24K long-context replay) | **KL `1.1790`** | `-9.2%` vs G4-7 (`1.2986`) across 4K-24K |
| `bfcl_v3` (`500/500`, `think=off`) | **`82.80%`** | `83.64%` (`414/495`) excl. 5 harness dup-system 400s |
| `ifeval` (`541/541`, `think=off`) | **4-avg `82.01%`** | P-strict `77.26%`, I-strict `83.93%`, P-loose `80.41%`, I-loose `86.45%` |
| `aime` 25+26 (`60/60`, `12.2K` cap) | **`83.33%`** | AIME25 `24/30`, AIME26 `26/30`; **`28/28 (100%)`** when `<12.2K` cap |
| `mmlu_redux` (`1,000/1,000`, `think=off`) | **`77.50%`** | **`88.27%`** (`775/878`) excluding `122` items truncated at `max_tokens=384` |
| `livecodebench` v6 (`89/175`, `6.1K` cap) | **`68.54%`** | Easy **`26/26 (100%)`**; **`38/39 (97.4%)`** when `<6.1K` cap |

## Quickstart (Pure ANE on Apple M6)

Clone the `bonsai-2.5` branch of `anemll-forge` and build the Swift Core AI bridge (`bash coreai/swift_bridge/build.sh`):

```zsh
# 1. Download and SHA-verify this bundle
python forge.py download --repo anemll/{repo_name} --output ~/Models/{repo_name}

# 2. One-time ANE compile (cached by macOS build + Python)
#    On M6 16 GB, optionally add `--ctx 32K` for extra macOS memory headroom.
python forge.py compile --build ~/Models/{repo_name}/coreai

# 3. Verify integrity and run a speculative smoke test
python forge.py quick-test --bundle ~/Models/{repo_name}

# 4. Serve OpenAI-compatible API (Pure ANE, 0 B GPU)
BUNDLE=~/Models/{repo_name} PORT=8766 scripts/bonsai25_ane_serve.sh
```

## Attribution & Licenses

- **Upstream target:** [prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit) (revision `aa432fd0e17612f6684e728d4d3c42b6656bcabb`, Apache-2.0), based on [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0, Copyright 2026 Alibaba Cloud).
- **Upstream drafter:** Derived from [ProCreations/Ternary-Bonsai-2-27B-DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2) (revision `4cfb6ad03268fed0f60ca96c1a659c0b1c77e50b`, Apache-2.0) and re-distilled for Bonsai 2.5 (G4-3).
- See `LICENSE`, `NOTICE`, `MODIFICATIONS.md`, `BONSAI_SOURCE.json`, `QWEN_SOURCE.json`, and `drafter/DFLASH2_SOURCE.json` for full provenance.
"""


def build_modifications(ctx_k: int) -> str:
    return f"""# Modifications ({ctx_k}K Pure-ANE Bundle)

This bundle is an independent ANEMLL Forge conversion of `prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit` (built on `Qwen/Qwen3.8-27B`) for the Apple M6 Neural Engine (Core AI):

1. **Quantization & QAT (`G4-8`, `2.15 bpw` ANE weights):** Converted PrismML's Hadamard-rotated ternary weights into Core AI `2x16` vector-LUT palettization with `400` rank-32 LoRA adapters and 8K-96K long-context QAT continuation (step 260).
2. **Core AI Pure-ANE packaging (`{ctx_k}K`):** Packed 64 layers into 8 shared-weight 8-layer `.aimodel` chunks (`g0_`/`g1_` aliases), a `head_T8.aimodel` vocabulary head, and `kv8` (INT8 K + INT8 V) cache functions up to `{ctx_k}K` (unused GPU/DecSplit entries stripped).
3. **Speculative drafter:** Re-distilled the 5-layer DFlash2 drafter (`ProCreations/Ternary-Bonsai-2-27B-DFlash2` init) for Bonsai 2.5 (G4-3), quantized to `m6_lut4_gptq` body-only (`dflash2_lut4_gptq_nohead.aimodel`), and paired with G4-8 `head_normw_fp16.npy` to share the target `head_T8.aimodel`.
4. **Host embedding:** Exported FP16 `model/embed_tokens_fp16.npy` in the original unrotated basis (inverting PrismML's `(E D) H` pack basis).
5. **Portable manifests:** Replaced local build machine paths in `coreai/manifest.json` and `drafter/dflash2_lut4_gptq_nohead.json` with relative paths and generated SHA-256 inventory `release.json`.
"""


def build_notice() -> str:
    return """ANEMLL Forge Ternary-Bonsai-2.5-27B Pure-ANE conversion with paired DFlash2 drafter

Upstream target: prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit
Revision: aa432fd0e17612f6684e728d4d3c42b6656bcabb
License: Apache-2.0 (preserved in LICENSE; PrismML notice included below).
PrismML NOTICE:
Ternary-Bonsai-2.5-27B is a ternary-quantized model based on Qwen3.8-27B, developed by PrismML.

Base architecture: Qwen/Qwen3.8-27B
Developed by the Qwen Team. Copyright 2026 Alibaba Cloud. Apache-2.0.
https://huggingface.co/Qwen/Qwen3.8-27B

Original drafter: ProCreations/Ternary-Bonsai-2-27B-DFlash2
Revision: 4cfb6ad03268fed0f60ca96c1a659c0b1c77e50b
License: Apache-2.0 (preserved in drafter/LICENSE and drafter/NOTICE).
Re-distilled for Ternary-Bonsai-2.5-27B by ANEMLL (G4-3).

ANEMLL Forge conversion, Core AI packaging, and quantization modifications are documented in MODIFICATIONS.md.
"""


def stage_one(src_build: Path, src_model: Path, src_drafter: Path, pack_dir: Path, out_dir: Path, cap_k: int) -> None:
    t0 = time.time()
    cap = cap_k * 1024
    repo_name = out_dir.name
    print(f"\n=== Staging {repo_name} (Pure-ANE {cap_k}K) -> {out_dir} ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Core AI chunks (stripped to Pure-ANE functions up to cap) + head_T8 + sanitized manifest
    cdir = out_dir / "coreai"
    cdir.mkdir(parents=True, exist_ok=True)
    src_man = json.loads((src_build / "manifest.json").read_text())
    man = sanitize_manifest(src_man, cap)

    uniq_files = list(dict.fromkeys(c["file"] for c in man["chunks"]))
    keep_by_file: dict[str, dict[str, str]] = {fname: {} for fname in uniq_files}
    for ch in man["chunks"]:
        amap = ch.get("alias") or {}
        for e in ch["entries"]:
            phys = amap.get(e, e)
            keep_by_file[ch["file"]][phys] = phys

    for fname in uniq_files:
        dst = cdir / fname
        if dst.exists():
            print(f"  [coreai] {fname} already staged, keeping", flush=True)
            continue
        t_c = time.time()
        tmp = cdir / (Path(fname).stem + ".partial.aimodel")
        shutil.rmtree(tmp, ignore_errors=True)
        kept, dropped = strip_functions.strip(src_build / fname, tmp, keep_by_file[fname])
        tmp.rename(dst)
        print(f"  [coreai] stripped {fname}: kept {len(kept)}, dropped {len(dropped)} ({time.time() - t_c:.1f}s)", flush=True)

    head_name = man["head"]["file"]
    if not (cdir / head_name).exists():
        _copy_tree(src_build / head_name, cdir / head_name)
    (cdir / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")

    # 2. Drafter (body-only shared head; always refresh so drafter upgrades overwrite cleanly)
    ddir = out_dir / "drafter"
    ddir.mkdir(parents=True, exist_ok=True)
    draft_pkg_name = "dflash2_lut4_gptq_nohead.aimodel"
    _copy_tree(src_drafter / draft_pkg_name, ddir / draft_pkg_name)
    dmeta = json.loads((src_drafter / "dflash2_lut4_gptq_nohead.json").read_text())
    dmeta["export"] = "g4_9/drafter_m6_all3_gptq"
    dmeta["target_export"] = MODEL_EXPORT_NAME
    dmeta["head_export"] = None
    (ddir / "dflash2_lut4_gptq_nohead.json").write_text(json.dumps(dmeta, indent=2) + "\n")
    for fname in ("config.json", "head_normw_fp16.npy", "selector.safetensors"):
        shutil.copy2(src_drafter / fname, ddir / fname)
    (ddir / "DFLASH2_SOURCE.json").write_text(json.dumps(build_drafter_source(draft_pkg_name), indent=2) + "\n")
    shutil.copy2(ROOT / "release/huggingface/LICENSE", ddir / "LICENSE")
    (ddir / "NOTICE").write_text(
        "Independent Bonsai DFlash2 adaptation by ProCreations (4cfb6ad, Apache-2.0), "
        "derived from z-lab/Qwen3.8-27B-DFlash2 and prism-ml/Ternary-Bonsai-2-27B. "
        "Re-distilled for prism-ml/Ternary-Bonsai-2.5-27B G4-8 by ANEMLL (G4-9) and quantized to m6_all3_gptq.\n"
    )

    # 3. Model tokenizer / config / FP16 embed_tokens
    mdir = out_dir / "model"
    mdir.mkdir(parents=True, exist_ok=True)
    for fname in MODEL_FILES:
        dst = mdir / fname
        if not dst.exists():
            shutil.copy2(src_model / fname, dst)

    # 4. Root documentation & provenance
    shutil.copy2(pack_dir / "LICENSE", out_dir / "LICENSE")
    shutil.copy2(ROOT / "release/huggingface/QWEN_SOURCE.json", out_dir / "QWEN_SOURCE.json")
    (out_dir / "BONSAI_SOURCE.json").write_text(json.dumps(build_bonsai_source(pack_dir), indent=2) + "\n")
    (out_dir / "NOTICE").write_text(build_notice())
    (out_dir / "MODIFICATIONS.md").write_text(build_modifications(cap_k))
    (out_dir / "README.md").write_text(build_readme(cap_k, repo_name, draft_pkg_name))

    # 5. Generate & verify release.json via hf_release
    print(f"  [manifest] hashing and validating {repo_name} ...", flush=True)
    ns = argparse.Namespace(
        bundle=out_dir,
        model_id=UPSTREAM_BONSAI_ID,
        model_revision=UPSTREAM_BONSAI_REV,
        plain=False,
    )
    rc = hf_release.make_manifest(ns)
    assert rc == 0, rc
    m = hf_release.load_manifest(out_dir)
    res = hf_release.verify(out_dir, m, "coreai")
    print(f"=== Staged & verified {repo_name} in {time.time() - t0:.1f}s: {res} ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    base = Path("/Volumes/SSD4TB/anemll-forge-research/bonsai25")
    ap.add_argument("--src-build", type=Path, default=base / "v8_g4_8_96k_no_att_int8mm")
    ap.add_argument("--src-model", type=Path, default=base / "model_g4_8")
    ap.add_argument("--src-drafter", type=Path, default=base / "drafter_g4_9_m6_all3_gptq")
    ap.add_argument("--pack-dir", type=Path, default=base / "pack")
    ap.add_argument("--stage-root", type=Path, default=base / "hf_stage")
    ap.add_argument("--ctxs", default="64,96", help="Comma-separated K caps to stage (default: 64,96)")
    a = ap.parse_args()
    strip_functions.require()
    for part in a.ctxs.split(","):
        cap_k = int(part.strip())
        out_dir = a.stage_root / f"anemll-forge-bonsai-2.5-27B-{cap_k}K"
        stage_one(a.src_build, a.src_model, a.src_drafter, a.pack_dir, out_dir, cap_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
