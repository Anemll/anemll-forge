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
            "effective_ane_bpw": 2.144,
            "bpw_scope": "64-layer body 24.35B params (5.67 GiB 2x16 VQ + 0.41 GiB 400x r32 LoRA = 6.08 GiB raw; 6.37 GiB / 2.137 bpw with 0.30 GiB lm_head); FP16 mmap embeddings (2.37 GiB) and 3-bit drafter (0.91 GiB) excluded",
            "ane_chunks_plus_head_gib": 6.523,
            "kv_cache": "kv8 (INT8 keys + INT8 values, per-token/head FP16 scales)",
            "att_int8mm": "",
        },
        "verified_quality": {
            "prep_parity": "401/401 matrices bit-exact (worst dense rel err 3.72e-05, head 4.69e-06)",
            "bf16_fold_parity_ev_vs_b25": {"mean_kl": 0.00531, "median_kl": 0.00118, "top1_pct": 97.12, "ppl": 2.3886},
            "m6_ane_kl_ev_40023pos": {"mean_kl": 0.005120, "median_kl": 0.001087, "p99_kl": 0.04698, "top1_pct": 97.08},
            "m6_ane_24k_replay_kl": 1.1790,
            "m6_ane_71k_needle": "PASS",
            "vllm_bf16_fold_prism_benchmarks_2433_xhigh_pure": {
                "aime_25_26_60_65k_think": {"pure_xhigh": "55/60 (91.67%; AIME25 28/30 = 93.33%, AIME26 27/30 = 90.00%)", "completed_think": "55/57 (96.49%)", "caps": 3, "mean_tok": 19986},
                "mmlu_redux_1000_32k_think": {"pure_xhigh": "925/1000 (92.50%)", "completed_think": "925/999 (92.59%)", "caps": 1, "mean_tok": 1795},
                "mmlu_redux_1000_2k_nothink": {"pure_xhigh": "887/1000 (88.70%)", "completed_think": "885/961 (92.09%)", "caps": 39, "mean_tok": 636},
                "gpqa_diamond_198_65k_think": {"pure_xhigh": "169/198 (85.35%)", "completed_think": "169/184 (91.85%)", "caps": 14, "mean_tok": 19370},
                "livecodebench_v6_175_65k_think": {"pure_xhigh": "146/175 (83.43%; E 43/43 = 100%, M 50/52 = 96.2%, H 53/80 = 66.2%)", "completed_think": "145/153 (94.77%)", "caps": 22, "mean_tok": 24264},
            },
            "vllm_bf16_fold_prism_benchmarks_2433_capped_pass1": {
                "aime_25_26_60_32k_think": {"hard_wall": "45/60 (75.00%)", "think_stop": "52/60 (86.67%; AIME25 25/30, AIME26 27/30)", "non_cap": "45/47 (95.74%)", "caps": 13},
                "livecodebench_v6_175_32k_think": {"hard_wall": "120/175 (68.57%)", "think_stop": "142/175 (81.14%; E 43/43, M 50/52, H 49/80)", "non_cap": "112/117 (95.73%)", "caps": 58},
                "gpqa_diamond_198_24k_think": {"hard_wall": "129/198 (65.15%)", "think_stop": "171/198 (86.36%)", "non_cap": "128/133 (96.24%)", "caps": 65},
                "mmlu_redux_1000_8k_think": {"hard_wall": "872/1000 (87.20%)", "non_cap": "867/909 (95.38%)", "caps": 91},
                "mmlu_redux_1000_2k_nothink": {"hard_wall": "887/1000 (88.70%)", "non_cap": "885/961 (92.09%)", "caps": 39},
            },
            "m6_ane_prism_benchmarks": {
                "bfcl_v3_500": "82.80% (414/500; 83.64% excl. 5 harness 400s)",
                "ifeval_541_nothink": "4-avg 82.01% (P-strict 77.26%, I-strict 83.93%, P-loose 80.41%, I-loose 86.45%)",
                "aime25_26_60_cap12k": "83.33% (50/60; 28/28=100.0% non-cap under 12.2K)",
                "mmlu_redux_1000_nothink": "77.50% raw at max_tokens=384; 88.27% (775/878) non-truncated",
                "livecodebench_v6_89_cap6k": "68.54% (61/89; Easy 26/26=100.0%; 38/39=97.4% non-cap under 6.1K)",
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
    target_ram = "16 GB+ (**verified `--ctx 48K`** at `+12.43 GiB` RAM delta / `3m31s` compile, or start with `--ctx 32K`; full `64K` verified at `+12.45 GiB` post-58K delta / `~15.3 GiB` peak)" if ctx_k <= 64 else "24 GB / 32 GB+ (peaks at `~19.9 GiB` at 96K, measured on a 32 GB M6 Mac mini)"
    ctxs_str = "8K, 16K, 32K, 48K, 64K" if ctx_k == 64 else "8K, 16K, 32K, 64K, 96K"
    rungs_str = "24K/40K/56K" if ctx_k == 64 else "24K/40K/48K/56K"
    seg_str = "[8K, 8K, 16K, 16K, 16K]" if ctx_k == 64 else "[8K, 8K, 16K, 32K, 32K]"
    compile_s = "3m31s with --ctx 48K; ~16-24m full 64K (8 stripped chunks, 42 functions/chunk; shorter with --ctx 32K)" if ctx_k == 64 else "19m27s (8 stripped chunks, 44 functions/chunk)"
    bundle_gib = "9.83 GiB"
    chunks_gib = "6.23 GiB"
    compile_cmd = (
        "# 2. One-time ANE compile (cached by macOS build + Python)\n"
        "#    Recommended on M6 16 GB: --ctx 48K (3m31s compile, +12.43 GiB RAM delta) or --ctx 32K:\n"
        "python forge.py compile --build ~/Models/{repo_name}/coreai --ctx 48K\n"
        "# python forge.py compile --build ~/Models/{repo_name}/coreai --ctx 32K   # smallest footprint\n"
        "#    On 24/32 GB+ (or to test full 64K on 16 GB), omit --ctx:\n"
        "# python forge.py compile --build ~/Models/{repo_name}/coreai"
        if ctx_k == 64 else
        "# 2. One-time ANE compile (cached by macOS build + Python)\n"
        "python forge.py compile --build ~/Models/{repo_name}/coreai"
    ).format(repo_name=repo_name)
    serve_cmd = (
        "# 4. Serve OpenAI-compatible API (Pure ANE, 0 B GPU)\n"
        "#    IMPORTANT: Pass matching CTX=49152 or CTX=32768 when using a capped compile:\n"
        "BUNDLE=~/Models/{repo_name} CTX=49152 PORT=8766 scripts/bonsai25_ane_serve.sh   # 48K\n"
        "# BUNDLE=~/Models/{repo_name} CTX=32768 PORT=8766 scripts/bonsai25_ane_serve.sh   # 32K\n"
        "# BUNDLE=~/Models/{repo_name} CTX=65536 PORT=8766 scripts/bonsai25_ane_serve.sh   # full 64K"
        if ctx_k == 64 else
        "# 4. Serve OpenAI-compatible API (Pure ANE, 0 B GPU)\n"
        "BUNDLE=~/Models/{repo_name} PORT=8766 scripts/bonsai25_ane_serve.sh"
    ).format(repo_name=repo_name)
    mem_row = (
        "| **48K capped (`--ctx 48K`, this bundle)** | `3m31s` | `70.9 tok/s` (8K code smoke) | `234 tok/s` cold prefill (`42,199`-tok 2/2 needle PASS) | `1.44 GiB` anon | `+10.98 GiB` | `+12.43 GiB` delta |\n"
        "| **64K full (this bundle)** | `~16-24m` | `43-65 tok/s` (8K code/JSON/think) | `302 -> 203 tok/s` prefill (normal power), `55,495`-tok 2/2 needle PASS (all 5 segs) | `1.54 -> 3.31 GiB` | `+8.16 -> +11.97 GiB` | `+12.45 GiB` delta (`~15.3 GiB` peak) |"
        if ctx_k == 64 else
        "| **96K Pure-ANE (this bundle)** | `19m27s` | `43-65 tok/s` (8K code/JSON/think) | `302 -> 176 tok/s` prefill (8K-96K needle PASS), `24-32 tok/s` decode (8K-64K) | `1.54 -> 4.46 GiB` | `~10.4 -> ~15.5 GiB` | `~11.9 -> ~19.9 GiB` |"
    )
    prefill_scaling = (
        "8K (`301.8` / `32.3`), 16K (`287.0` / `24.0`), 32K (`254.6` / `26.6`), 48K (`234` tok/s at 42K, 2/2 dual-needle PASS), 64K (`203.4` / `30.2` tok/s prefill / decode; 55.5K 2/2 dual-needle PASS across all 5 segments) - 5/5 context ladder PASS (3-bit G4-9 drafter, measured on 32 GB M6 Mac mini)."
        if ctx_k == 64 else
        "8K (`301.8` / `32.3`), 16K (`287.0` / `24.0`), 32K (`254.6` / `26.6`), 64K (`203.4` / `30.2` tok/s prefill / decode), 96K (`175.6` tok/s prefill) - 5/5 needle PASS (measured on 32 GB M6 Mac mini)."
    )
    title_suffix = "Pure-ANE 32K / 48K / 64K" if ctx_k == 64 else f"Pure-ANE {ctx_k}K"
    top_note = (
        "\n> **This `-64K` bundle supports native `32K`, `48K`, and `64K` builds from one download** (`--ctx 32K`, `--ctx 48K`, or full `64K`, segments `[8K, 8K, 16K, 16K, 16K]`). On Apple M6 16 GB, `--ctx 48K` (`CTX=49152`) is live-verified at **`+12.43 GiB` RAM delta** (`3m31s` compile); `--ctx 32K` (`CTX=32768`) and full `64K` (`CTX=65536`) are also supported.\n"
        if ctx_k == 64 else ""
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

# {repo_name} ({title_suffix})
{top_note}

Pure Apple Neural Engine (Core AI) conversion of **[prism-ml/Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit)** (`G4-8` `2x16` VQ + `400` rank-32 LoRA + 8K-96K long-context QAT continuation, **`2.15 bpw`** over the 24.35B 64-layer body weights: `6.08 GiB` raw = `5.67 GiB` VQ + `0.41 GiB` LoRA, with `lm_head`, FP16 `mmap` embeddings, and 3-bit drafter outside), paired with the body-only **G4-9 Bonsai-2.5 DFlash2** speculative drafter (`{drafter_pkg_name}`, `m6_all3_gptq` 3-bit `2x64` VQ, `685 MiB`, sharing the target `head_T8.aimodel`).

- **Target hardware:** Apple **M6** ({target_ram}; macOS 27+, Core AI bonded compile mode 2).
- **Execution mode:** **100% Pure ANE** (`0 B` GPU memory required; no special `com.apple.aned` permissions required).
- **Context ladder:** **{ctxs_str}** (`kv8` INT8 keys + INT8 values, segments `{seg_str}`, plus rung-sliced `{rungs_str}` decode entries).
- **Cold ANE compile (M6):** `{compile_s}`; warm load `~2.6s`.
- **Bundle size:** `{bundle_gib}` (`{chunks_gib}` 8 target chunks + `0.30 GiB` `head_T8` + `0.67 GiB` 3-bit G4-9 `m6_all3_gptq` drafter + `0.24 GiB` selector + `2.40 GiB` FP16 host embedding & tokenizer). `embed_tokens_fp16.npy` (`2.37 GiB`) is opened with `mmap_mode="r"`, so only touched token rows page into RAM and clean pages drop under memory pressure without swapping.
- **Quantization & QAT compute cost:** `7.32 GPU-hrs` (`~$8.10` pure compute on `1x` GPU: 3-pass Hessian LoftQ `2x16` + `r=32`, `0-8K` gentle QAT, `8K-96K` long-context QAT); `8.16 GPU-hrs` (`~$9.05`) including the 3-bit G4-9 DFlash2 drafter (`10.37 h` / `12.57 h` billed end-to-end; see `docs/QUANTIZATION.md`).

## Measured M6 Pure-ANE Performance & Memory (32 GB M6 Mac mini)

| Bundle | Cold Compile | Short 8K Decode | Mid/Long Cold Prefill & Decode | Process Footprint | ANE Wired Delta | Est. Total RAM |
|---|---:|---:|---|---:|---:|---:|
{mem_row}

- **Short 8K decode (3-bit G4-9 drafter):** `43-65 tok/s` on structured/code/think (`JSON 45-65`, `copy-edit 59`, `think 43-48`, `code 44-47`); `36.6 tok/s` 5-task mean including explain (`30.8`) and prose (`20.4`).
- **Mid-to-long-context Pure-ANE scaling:** {prefill_scaling}
- **Two-Mac TP2 (`2x ANE + 2x GPU` over TB4 RDMA, same `G4-8` weights + `G4-9` `2x GPU` drafter):** up to **`139.4 tok/s`** decode on HumanEval 1 at 8K (`117.5 tok/s` at 96K), **`1,346 -> 854 tok/s`** cold prefill (8K-96K), and `~7.5 / ~6.4 GiB` per Mac at 96K (fits two 16 GB M6 Macs).

## Verified Quality (G4-8 Step 260, `2.15 bpw` Body VQ + `r=32` LoRA)

### 1. Conversion Fidelity vs. Upstream Bonsai 2.5 (`0-96K` KL & On-Device M6 ANE Verification)

Direct apples-to-apples logit and behavioral verification against upstream `prism-ml/Ternary-Bonsai-2.5-27B`:

| Metric | Result | Notes |
|---|---:|---|
| Prep matrix parity | **401/401 bit-exact** | Worst dense rel err `3.72e-05`, `lm_head` `4.69e-06` |
| Software BF16 fold (`ev_vs_b25`) | **KL `0.00531`** | Median `0.00118`, top-1 **`97.12%`**, `ppl 2.3886` |
| M6 ANE Gate 1 (`ev_`, 40,023 pos) | **KL `0.005120`** | Median `0.001087`, p99 `0.04698`, top-1 **`97.08%`** |
| `onpolicy_eval` vs native B2.5 | **KL `0.268`** | Top-1 **`89.06%`** (`-12.8%` KL vs G4-7) |
| `holdout_agentic` (`0-8K`) | **KL `0.364`** | Median `0.00428`, top-1 **`87.28%`** (`-11.6%` vs G4-7) |
| `dev_32k` (`0-32K` overall) | **KL `0.538`** | Median `0.00780` (`-8.7%` vs G4-7) |
| `eval_64k96k` (`64K + 96K`) | **KL `0.423`** | Median `0.00328`, top-1 **`86.80%`** (`-11.9%` vs G4-7) |
| M6 ANE Gate 2 (`24K` replay) | **KL `1.1790`** | `-9.2%` vs G4-7 (`1.2986`) across 4K-24K |
| Behavioral & `<think>` gate | **PASS** | `10/10` code, `8/10` tools, `10K` needle & `16K` edit PASS; `<think>` `230.5` vs native `234.1` mean tok (`8/8` clean `</think>`) |
| `bfcl_v3` (`500/500`, M6 ANE, `think=off`) | **`82.80%`** | On-device non-thinking prompt check (`83.64%` excl. 5 harness 400s); not directly comparable to PrismML's native `xhigh` BFCL v3 |
| `ifeval` (`541/541`, M6 ANE, `think=off`) | **4-avg `82.01%`** | P-strict `77.26%`, I-strict `83.93%`, P-loose `80.41%`, I-loose `86.45%` |

### 2. Pure Unmodified `xhigh` Benchmarks vs. PrismML Reference (2,433 Problems, 65K/32K, Zero `THINK_STOP`)

| Benchmark | Qwen3.8 FP16 (PrismML) | Bonsai 2.5 27B (PrismML `xhigh`) | ANEMLL G4-8 (`2.15 bpw`, Pure `xhigh` BF16 Fold) | Completed `</think>` Acc & Stats |
|---|---:|---:|---:|---|
| **MMLU-Redux** (`1,000`, `think=ON`, 32K) | `91.5` | `89.1` | **`92.50%`** (`925/1,000`) | `92.59%` (`925/999`) completed, `1` cap hit, mean `1,795` tok (`think=OFF` 2K: **`88.70%`** `887/1,000`, `92.09%` completed, `39` cap hits, mean `636` tok) |
| **AIME 2025 + 2026** (`60`, 65K) | `94.6` *(AIME26)* | `94.2` *(AIME26)* | **`91.67%`** (`55/60`: AIME25 **`93.33%`** `28/30`, AIME26 **`90.00%`** `27/30`) | `96.49%` (`55/57`) completed, `3` cap hits, mean `19,986` tok |
| **GPQA Diamond** (`198`, 65K) | `90.5` | `87.7` | **`85.35%`** (`169/198`) | `91.85%` (`169/184`) completed, `14` cap hits, mean `19,370` tok (prior 24K `THINK_STOP` rescue: `86.36%` `171/198`) |
| **LiveCodeBench v6** (`175`, 65K) | `87.6` | `83.0` | **`83.43%`** (`146/175`) | E `43/43` (`100%`), M `50/52` (`96.2%`), H `53/80` (`66.2%`); `94.77%` (`145/153`) completed, `22` cap hits, mean `24,264` tok |

*Evaluation note: Upstream Qwen3.8 FP16 and Bonsai 2.5 27B columns are PrismML's published full-budget `xhigh` results ([source](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)). ANEMLL G4-8 scores are **pure unmodified `xhigh`** evaluations of the exact G4-8 Step 260 (cum step 560) `2.15 bpw` VQ + `r=32` LoRA weights (`ev_vs_b25 KL = 0.00531`, `top1 = 97.12%`, BF16-fold vLLM on A100, BF16 KV cache, official PrismML sampling, single pass, **zero `THINK_STOP`**, 65K cap on AIME/GPQA/LCB and 32K on MMLU-Redux think).*

## Recommended Sampling Parameters (Official Bonsai 2.5 Defaults)

- **Thinking mode (`xhigh` default):** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`
- **Non-thinking / instruct mode:** `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`

## Quickstart (Pure ANE on Apple M6)

Clone the **[`bonsai-2.5`](https://github.com/Anemll/anemll-forge/tree/bonsai-2.5)** branch of **[Anemll/anemll-forge](https://github.com/Anemll/anemll-forge/tree/bonsai-2.5)** and build the Swift Core AI bridge:

```zsh
# 0. Clone the bonsai-2.5 branch, install inference deps (includes coreai-core), and build the Swift Core AI bridge
git clone -b bonsai-2.5 https://github.com/Anemll/anemll-forge.git
cd anemll-forge
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-inference.txt
bash coreai/swift_bridge/build.sh

# 1. Download and SHA-verify this bundle
python forge.py download --repo anemll/{repo_name} --output ~/Models/{repo_name}

{compile_cmd}

# 3. Verify integrity and run a speculative smoke test
python forge.py quick-test --bundle ~/Models/{repo_name}

{serve_cmd}
```

## Attribution & Licenses

Created using Bonsai by **[Prism ML](https://prismml.com)** (Copyright 2026-present Prism ML, Inc., Apache-2.0).

- **Upstream target:** [prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit) (revision `aa432fd0e17612f6684e728d4d3c42b6656bcabb`, Copyright 2026-present Prism ML, Inc., Apache-2.0), built from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Copyright 2026 Alibaba Cloud, Apache-2.0).
- **Upstream drafter:** Derived from [ProCreations/Ternary-Bonsai-2-27B-DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2) (revision `4cfb6ad03268fed0f60ca96c1a659c0b1c77e50b`, Apache-2.0) and re-distilled for Bonsai 2.5 G4-8 (G4-9 `m6_all3_gptq`).
- See `LICENSE`, `NOTICE`, `MODIFICATIONS.md`, `BONSAI_SOURCE.json`, `QWEN_SOURCE.json`, and `drafter/DFLASH2_SOURCE.json` for full Apache-2.0 notices and provenance.
"""


def build_modifications(ctx_k: int) -> str:
    return f"""# Modifications ({ctx_k}K Pure-ANE Bundle)

This bundle is an independent ANEMLL Forge conversion created using Bonsai by Prism ML (`prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit`, built from `Qwen/Qwen3.8-27B`) for the Apple M6 Neural Engine (Core AI):

1. **Quantization & QAT (`G4-8`, `2.15 bpw` body ANE weights):** Converted Prism ML's Hadamard-rotated ternary weights into Core AI `2x16` vector-LUT palettization with `400` rank-32 LoRA adapters and 8K-96K long-context QAT continuation (step 260).
2. **Core AI Pure-ANE packaging (`{ctx_k}K`):** Packed 64 layers into 8 shared-weight 8-layer `.aimodel` chunks (`g0_`/`g1_` aliases), a `head_T8.aimodel` vocabulary head, and `kv8` (INT8 K + INT8 V) cache functions up to `{ctx_k}K` (unused GPU/DecSplit entries stripped).
3. **Speculative drafter:** Re-distilled the 5-layer DFlash2 drafter (`ProCreations/Ternary-Bonsai-2-27B-DFlash2` init) for Bonsai 2.5 G4-8 (G4-9), quantized to `m6_all3_gptq` (3-bit `2x64` VQ, `685 MiB`) body-only (`dflash2_lut4_gptq_nohead.aimodel`, `MASK_SCALE=1.0`), and paired with G4-8 `head_normw_fp16.npy` to share the target `head_T8.aimodel`.
4. **Host embedding:** Exported FP16 `model/embed_tokens_fp16.npy` in the original unrotated basis (inverting Prism ML's `(E D) H` pack basis).
5. **Portable manifests:** Replaced local build machine paths in `coreai/manifest.json` and `drafter/dflash2_lut4_gptq_nohead.json` with relative paths and generated SHA-256 inventory `release.json`.
"""


def build_notice() -> str:
    return """ANEMLL Forge Ternary-Bonsai-2.5-27B Pure-ANE conversion with paired DFlash2 drafter
Created using Bonsai by Prism ML.

Upstream target: prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit
Revision: aa432fd0e17612f6684e728d4d3c42b6656bcabb
License: Apache-2.0 (preserved in LICENSE).

Upstream Prism ML NOTICE.txt (verbatim):
This software is copyright 2026-present Prism ML, Inc. It is available under the Apache 2.0 license.
If you publicly deploy or redistribute this software, we would appreciate attribution such as: "Created using Bonsai by Prism ML."

This software is built from Qwen3.8-27B, Copyright 2026 Alibaba Cloud, which is available under the Apache 2.0 License: https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE

Original drafter: ProCreations/Ternary-Bonsai-2-27B-DFlash2
Revision: 4cfb6ad03268fed0f60ca96c1a659c0b1c77e50b
License: Apache-2.0 (preserved in drafter/LICENSE and drafter/NOTICE).
Re-distilled for Ternary-Bonsai-2.5-27B G4-8 by ANEMLL (G4-9).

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
