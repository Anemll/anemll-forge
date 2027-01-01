# ANEMLL Forge (`skycua-vq3` branch — SkyCUA-27B on Apple M6 ANE + GPU)

> **Prebuilt CoreAI weights are coming soon** — we will publish the CoreAI packages (INT8 ANE Vision, 3-bit VQ ANE / Shared-Weights ANE+GPU Hybrid, and Two-Mac TP2) on Hugging Face after confirming and uploading the **Two-Mac TP2** conversion. In the meantime, this branch contains the complete export, CoreAI build, zero-copy HWX GPU table mapper, evaluator, and interactive browser demo.

## SkyCUA-27B on Apple M6 (3-bit VQ + INT8 ANE Vision + Shared-Weights ANE+GPU Hybrid)

This branch adapts **[SkyCUA-27B](https://huggingface.co/Accio-Lab/SkyCUA-27B)** ([Accio-org/SkyCUA](https://github.com/Accio-org/SkyCUA) · [Project Page](https://accio-org.github.io/SkyCUA) · [arXiv:2612.48821](https://arxiv.org/pdf/2612.48821) · [HF Collection](https://huggingface.co/collections/Accio-Lab/skycua)) onto ANEMLL Forge's 3-bit Vector-Quantized **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** backbone for real-time computer-use (GUI grounding, reflex games, and causal text typing) on a single **32 GB Apple M6** Mac.

### Architecture Highlights
- **3-bit VQ Backbone + SkyCUA Adapter (`+0.62 GiB` FP16):** Fuses all 298 SkyCUA `r=64` (`alpha=128`) LoRA matrices into Release 0.2's 3-bit VQ low-rank correction factors (rank 64 MLP, rank 128 mixers) and extracts SkyCUA's 63 `UnifiedHeads` / learned slot tensors (`scripts/skycua_adapter_export.py`).
- **100% CoreAI ANE Vision Encoder (`464 MB` INT8):** 3-chunk CoreAI ANE export of Qwen3.8-27B's 27-block ViT + DeepStack merger (`coreai/export_qwen38_vision_coreai.py`), returning both merged visual embeddings (`0.99935` cos sim vs BF16) and pre-merger visual features (`0.99993` cos sim vs BF16) in **`112–459 ms`** (`9/9` functions `fullyPlacedOnANE`, `noGPUActivity`, bonded compile **Mode 2**).
- **Zero-Copy Shared-Weights ANE + Metal GPU Hybrid (`0 MB` duplicated LUT weights):** One weight copy in unified memory (`coreai/v8_hybrid/`). ANE executes all 64 FFN layers (`ffn2_L*`, 128-row paired, `144/144` functions `fullyPlacedOnANE`, bonded Mode 2) while Metal GPU simultaneously pipelines all 64 mixers (48 Gated DeltaNet + 16 Full-Attention with 3D M-RoPE and post-RoPE query taps for SkyCUA's 384-head `ActionAttention`) by `mmap`ping the palettized LUT weights directly from the compiled ANE `model.hwx` `__KERN_*` segments.
- **512-Token Static Prefix Caching & Causal Text Writer:** Snapshots GPU KV cache + all 48 DeltaNet recurrent states once per system prompt, and hands GPU KV/state directly to the shared-weight ANE `v8_8k` + `head_T8` decoder for `type(...)` / `open_app(...)` actions.
- **Mode 2 ANE Bonded Compile Compliance:** Enforces `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` on M6 (H18) across every build and runtime entry point, verified with `coreai/verify_ane_manifest.py`.

### Measured Performance on Apple M6 (32 GB, macOS 27.3 `26C5047e`)

| Benchmark | ANE-Only Cold | ANE-Only Warm (prefix cache) | Hybrid ANE+GPU Cold | Hybrid ANE+GPU Warm (512-tok prefix cache) | Accuracy |
|---|---:|---:|---:|---:|---|
| **Click Grid `16×16`** (`448×448` infer) | `3320 ms` (`18 CPM`) | `1270 ms` (`47 CPM`) | `1928 ms` (`31 CPM`) | **`533 ms` (`112 CPM`, ViT `111 ms` + LLM `407 ms`)** | **100% HIT** |
| **Whac-A-Mole `3×3`** (`480×300` infer) | — | — | `1346 ms` (`45 CPM`) | **`546 ms` (`110 CPM`, ViT `112 ms` + LLM `421 ms`)** | **100% HIT (`1–6 px`)** |
| **Desktop · LibreOffice Format** (`1106 tok`) | `4820 ms` (`pf 4052 ms`) | `2640 ms` (`pf 2150 ms`) | `3380 ms` (`pf 2054 ms`) | **`1644 ms` (`pf 1157 ms`, `vis 453 ms`)** | `(118, 38)` **`0.0 px`** |
| **Web · Gmail Search Click** | `4560 ms` | — | `2495 ms` (`pf 2000 ms`) | **`1648 ms` (`pf 1162 ms`, `vis 453 ms`)** | `(348, 33)` exact |
| **Web · Gmail Causal Text Writer** | `5190 ms` (`wr 615 ms`) | — | `3367 ms` (`pf 1934 ms`, `wr 673 ms`) | **`2385 ms` (`pf 1243 ms`, `wr 649 ms`)** | **`type("invoice")`** |
| **Mobile · Wikipedia Random Article** | `3720 ms` | — | `1985 ms` (`pf 1652 ms`) | **`1134 ms` (`pf 812 ms`, `vis 295 ms`)** | `(268, 163)` exact |

- **Warm startup:** **`1.0 s`** (`16/16` chunks + zero-copy Metal HWX `mmap` + ANE Vision).
- **Prefill throughput:** `~284 tok/s` (ANE-only) → **`~560 tok/s`** (Shared-Weights ANE+GPU Hybrid).
- **Quality:** Pixel-identical to ANE-only and GGUF `UD-Q5_K_XL` (`4/4` desktop/web/mobile pass).

### SkyCUA Workflow & Interactive Visual Demo

> **Note on Hybrid mode:** Shared-Weights ANE+GPU Hybrid reads compiled weights directly from `/Library/Caches/com.apple.aned`, requiring the same one-time SIP filesystem exemption (`csrutil enable --without fs` + `chmod +a` read ACL) described under [Hybrid ANE + GPU](#release-03-three-ways-to-run-it) below. ANE-only mode (`skycua_ane_demo.py` without `--hybrid`) runs under stock macOS security.

```sh
# 1. Fuse SkyCUA-27B LoRA onto 3-bit VQ release export + extract UnifiedHeads
python scripts/skycua_adapter_export.py

# 2. Export & audit INT8 CoreAI ANE Vision Encoder (Mode 2)
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 python coreai/export_qwen38_vision_coreai.py

# 3. Build Shared-Weights V8 ANE chunks (16 chunks x 9 entries) & map zero-copy HWX GPU tables
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 python coreai/v8_hybrid/build_skycua_v8_shared.py
python coreai/v8_hybrid/prep_skycua_gpu.py --workers 4

# 4. Run accuracy & latency benchmark (Cold + Warm 512-tok prefix cache)
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 python coreai/v8_hybrid/skycua_hybrid_eval.py

# 5. Launch the interactive browser demo (Click Grid 16x16, Whac-A-Mole 3x3, Desktop/Web/Mobile + Live Mac Capture)
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 python coreai/skycua_ane_demo.py --hybrid --open
```

### Roadmap (Next)
- **Two-Mac TP2 (`model64_skycua`, `tp0` + `tp1`):** Tensor-parallel SkyCUA-27B across two M6 Macs over Thunderbolt RDMA, followed by uploading the verified CoreAI weight bundles (Vision + Single-Mac Hybrid/ANE + Two-Mac TP2) to Hugging Face.

---

# ANEMLL Forge

**A research project for inference of large dense language models on the M6 Apple Neural Engine.** ANEMLL Forge shares inference code, quantization and conversion workflows, experiments, and lessons about Core AI, Core ML, compiler behavior, and ANE architecture.

The first model is an independent ANEMLL adaptation of **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)**, developed by the **Qwen Team / Alibaba Cloud**. The release runs a **Core AI target with a Swift bridge and the matching Core AI DFlash2 speculative drafter**. Both target and drafter are included in the model bundle. Core ML conversion code and research findings remain available for reproduction and learning.

**Release 0.2** replaces the quantized weights: every MLP matrix is a three-bit vector lookup table, the token mixers get online Hadamard rotations, and the weights are fitted by GPTQ and quantization-aware training (QAT) against the BF16 model. On the M6 ANE, KL-512 to BF16 falls from 0.184 to **0.052** and top-1 agreement rises from 86.0% to **91.9%**, at the previous packages' speed and with less compiled ANE memory. Details: [quantization](docs/QUANTIZATION.md#release-02-three-bit-mlp-and-token-mixer-rotations).

**Release 0.2.1** (19 October 2026, M6) runs the same release 0.2 weights with up to **192K context** (196,608 tokens), from [anemll/anemll-forge-qwen3.8-27B-192K](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-192K). Memory changes make it fit on a 32 GB Mac: an INT8 key and value cache (32.25 KiB per position, a third less than release 0.2's cache), drafters that use the target's output head (0.74 GB of Neural Engine memory instead of 1.60 GB, same speed), prefill rows chosen per context entry, and one cache allocated at a time as the context grows. See the [release 0.2.1 notes](docs/RELEASE_NOTES_v0.2.1.md) and [how to run it](#long-context-release-021-m6).

**Release 0.3** (30 November 2026, M6) adds the harness-hub [Super Adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter), a LoRA trained with reinforcement learning inside the coding agents pi, Hermes Agent and OpenCode ([Harness adapters at scale](https://huggingface.co/blog/harness-adapters-at-scale)), fused into release 0.2's fp16 low-rank correction factors (**Forge C1**; the 3-bit weights are unchanged), with a drafter re-distilled on the adapted model, and three ways to run it:

- **ANE only**, this branch, up to 96K: [anemll/anemll-forge-qwen3.8-27B-96K-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1), no macOS security changes.
- **Hybrid ANE + GPU**, branch [`v8-gpu-ane-prefill`](https://github.com/Anemll/anemll-forge/tree/v8-gpu-ane-prefill): the same packages, with the GPU on the token mixers and the long-context attention.
- **Two-Mac TP2 ANE + GPU**, branch [`RDMA-tp2`](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2#two-mac-tensor-parallel-tp2-branch-rdma-tp2): every layer split across two M6 Macs over Thunderbolt 4 RDMA, [anemll/anemll-forge-qwen3.8-27B-TP2-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1); at 32K, prefill 1,027 tok/s and decode 79.6 tok/s against 513 and 43.8 on one Mac.

Release 0.3 is **M6 only** for now: its packages use the M6's FP8 attention and carry no M5 function set; M5 support for C1 is planned after this release. The hybrid and TP2 are research builds that lower macOS security (below). On held-out agent sessions C1's KL to BF16 + adapter is 0.360, against 0.625 for the exact adapter on the release weights; on generic chat it moves further from BF16 (KL-512 0.076 against 0.052). See the [release 0.3 notes](docs/RELEASE_NOTES_v0.3.md), [three ways to run it](#release-03-three-ways-to-run-it) and [how to run Forge C1](#release-03-the-super-adapter-forge-c1-m6-up-to-96k).

**Ternary-Bonsai-2.5-27B (Pure-ANE, M6 16 GB+)**, branch [`bonsai-2.5`](https://github.com/Anemll/anemll-forge/tree/bonsai-2.5): Pure Apple Neural Engine (0 B GPU, stock macOS security) conversion created using Bonsai by **[Prism ML](https://prismml.com)** ([prism-ml/Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit), `2.15 bpw` body VQ + rank-32 LoRA + 3-bit DFlash2 speculative drafter). Published bundles: **[anemll/anemll-forge-bonsai-2.5-27B-64K](https://huggingface.co/anemll/anemll-forge-bonsai-2.5-27B-64K)** (`32K / 48K / 64K` from one `9.83 GiB` download; M6 16 GB+ verified at `--ctx 48K`, `+12.43 GiB` RAM delta) and **[anemll/anemll-forge-bonsai-2.5-27B-96K](https://huggingface.co/anemll/anemll-forge-bonsai-2.5-27B-96K)** (M6 24/32 GB+). Pure unmodified `xhigh` benchmarks (2,433 problems, zero `THINK_STOP`): MMLU-Redux **92.50%**, AIME 25+26 **91.67%**, GPQA Diamond **85.35%**, LiveCodeBench v6 **83.43%**. Article: [Ternary-to-VQ: Running Bonsai 2.5 27B on the Apple Neural Engine (M6)](https://github.com/Anemll/anemll-forge/blob/bonsai-2.5/docs/papers/Bonsai_on_a_Mac_mini_dark.html) ([rendered preview](https://htmlpreview.github.io/?https://github.com/Anemll/anemll-forge/blob/bonsai-2.5/docs/papers/Bonsai_on_a_Mac_mini_dark.html)). Clone with `git clone -b bonsai-2.5 https://github.com/Anemll/anemll-forge.git`.

The [quantization training guide](docs/QUANTIZATION_TRAINING.md) covers the included GPTQ, centroid fitting, QAT, corpus generation and export materialization code, with source provenance and reproduction limits.

**Paper:** [Three Bit MLP Vector Quantization in Apple Neural Engine (PDF)](docs/papers/anemll-forge-v02.pdf) — release 0.2 methods, diagrams, evaluations and references.

## Release 0.3: three ways to run it

| | Runs on | Code | macOS security changes |
|---|---|---|---|
| **ANE only** | one M6 | this branch (`main`) | none |
| **Hybrid ANE + GPU** | one M6 | branch [`v8-gpu-ane-prefill`](https://github.com/Anemll/anemll-forge/tree/v8-gpu-ane-prefill) | Reduced security: SIP filesystem protections off, one read grant on the ANE compile cache |
| **Two-Mac TP2, ANE + GPU** | two M6 Macs, one Thunderbolt 4 cable | branch [`RDMA-tp2`](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2#two-mac-tensor-parallel-tp2-branch-rdma-tp2) | Reduced security: third-party kexts for RDMA over Thunderbolt 4, SIP kext signing and filesystem protections off, the same read grant |

**ANE only (this branch).** The model runs entirely on the Neural Engine with stock macOS security. Besides release 0.2 and the 192K packages of release 0.2.1, this branch now runs **Forge C1**, release 0.2 with the harness-hub super-adapter fused into its fp16 low-rank correction factors ([anemll/anemll-forge-qwen3.8-27B-96K-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1); the adapter: [Harness adapters at scale](https://huggingface.co/blog/harness-adapters-at-scale)). It reads that repository's Core AI packages directly, the same packages the hybrid runs. How to run it: [Forge C1](#release-03-the-super-adapter-forge-c1-m6-up-to-96k).

**Hybrid ANE + GPU (research branch).** The GPU takes over the token mixers (attention and DeltaNet) during prefill, while the Neural Engine runs the MLPs, and the attention over the KV history during decode; prefill is about twice the Neural Engine alone (590 to 660 tok/s at 2K to 16K against about 300). The GPU reads the Neural Engine's own compiled weights instead of holding a second copy, and those live in `/Library/Caches/com.apple.aned`, which System Integrity Protection guards. Once per Mac:

1. In recoveryOS (hold the power button until "Options" appears), Utilities > Terminal: `csrutil enable --without fs` (filesystem protections off, everything else on), then restart.
2. Grant your user read access to the compile cache:
   `sudo chmod -R +a "user:$(id -un) allow list,search,read,readattr,readextattr,readsecurity,file_inherit,directory_inherit" /Library/Caches/com.apple.aned`

This lowers the security of the whole Mac; use a dedicated research machine. Builds: [V8-96K](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-V8-96K) and Forge C1 (`VARIANT=c1`); every step is in the branch's [DEPLOY.md](https://github.com/Anemll/anemll-forge/blob/v8-gpu-ane-prefill/research/v8_prefill/hf/DEPLOY.md) and [why it needs these changes](https://github.com/Anemll/anemll-forge/blob/v8-gpu-ane-prefill/research/v8_prefill/README.md#requirements-root-and-sip).

**Two-Mac TP2 (research branch).** Every layer is split across two M6 Macs, which exchange partial results over RDMA on a Thunderbolt 4 cable, each running the hybrid on its half. With Forge C1 at 32K context, prefill reaches 1,027 tok/s and decode 79.6 tok/s, against 513 and 43.8 tok/s for one Mac running the hybrid ([the article](https://github.com/Anemll/anemll-forge/blob/RDMA-tp2/docs/papers/tp2-two-mac/paper.md), model [anemll/anemll-forge-qwen3.8-27B-TP2-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1)). Apple supports RDMA over Thunderbolt only on Thunderbolt 5 Macs ([TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)); on Thunderbolt 4 it needs side-loaded drivers from [Anemll/tb4-rdma-enabler](https://github.com/Anemll/tb4-rdma-enabler). On both Macs, in recoveryOS:

1. Utilities > Startup Security Utility: **Reduced Security**, and check "Allow user management of kernel extensions from identified developers".
2. Utilities > Terminal: `csrutil enable --without kext --without fs` (kext signing off for the RDMA drivers, filesystem protections off for the GPU's access to the Neural Engine's weights), then `rdma_ctl enable`. Restart without reopening Startup Security Utility.
3. Back in macOS: install the drivers with the fork's `rdma-setup.sh`, and grant the same compile-cache read access as for the hybrid.

Tested on macOS 27.3 build 26C5047e only: with the RDMA drivers loaded, Neural Engine calls hung on 27.2, 27.2.1 and a 27.3 beta. The workflow, launch and tests: [the branch README](https://github.com/Anemll/anemll-forge/tree/RDMA-tp2#two-mac-tensor-parallel-tp2-branch-rdma-tp2).

## Hardware and software

- **M6 is the main development and performance target.** M5, M5 Pro, and M5 Max are also supported; expect roughly half the M6 throughput (about 2× slower) for comparable ANE workloads. This is approximate guidance, not a matched benchmark across every chip and context size. The release 0.2.1 long-context packages (192K) and release 0.3 (the Super Adapter, Forge C1) are M6 only for now; M5 support for C1 is planned after release 0.3.
- **macOS 27 with a compatible Xcode 27 / Core AI SDK.** The bridge was checked with Apple Swift 6.4. Older macOS/SDK versions without `CoreAI` cannot build this runtime.
- **Python 3.11** for inference; **Node.js 22.19 or newer** and npm for optional Pi coding sessions.
- **32 GB or more unified memory is recommended.** Start with 16K context. The paired bundle is approximately 16 GB; allow additional disk space for downloads and compilation caches (11–14 GB was observed for a cold target compilation).

The first start of a model on a given macOS build compiles every package for the ANE once (about 20 to 25 minutes for the full target on M6); later starts load from the cache in seconds. Startup prints `[ANE compile]` lines: how many packages still need compiling, an estimate, per-package progress with the time left, and build options that compile faster ([measured times and a sample readout](docs/SERVER.md#first-start-compile-time-and-readout)). Stopping is safe at any point (Ctrl-C, or `scripts/qwen38_server.sh stop`): finished packages stay cached and the next start resumes. To compile ahead without starting the server, run `python forge.py compile --build "$FORGE_BUNDLE/coreai"` with the same Python as the server (the cache is keyed by macOS build and Python: its bundle identifier, such as `org.python.python` for Homebrew's framework Python, else its executable name); add `--force` to drop that Python's cached specializations of the build and recompile every package. If a load crashes on a cached package, `forge.py compile` and `forge.py serve` purge that package and retry once. M5-family users should read the [cold-compilation issue and cache pre-warming workaround](docs/SESSION_LESSONS.md#release-preparation-diagnostic-m5m5-max-cold-compile-crash-bonded-vs-non-bonded-september-29) if the compiler reports a topological-sort failure. The runtime selects the ANE bonded compile mode by SoC generation: `1` on the M5 family (H17) and `2` on M6 and newer (H18+); pre-M5 chips are unsupported and fail before loading. An explicit `MPSGRAPH_ANE_BONDED_COMPILE_MODE` still overrides the policy, and startup and `/health` report the effective mode. See the [ANE compile mode policy](docs/ANE_COMPILE_MODE_POLICY.md). [Environment details](docs/ENVIRONMENT.md) distinguish prepared-bundle inference from the separate conversion toolchain.

## 1. Set up the inference environment

Install Python 3.11 and the compatible Xcode toolchain, then run:

```sh
git clone https://github.com/Anemll/anemll-forge.git
cd anemll-forge

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-inference.txt

python forge.py doctor
xcrun swiftc --version
bash coreai/swift_bridge/build.sh
```

The requirements file provides starting version pins for inference from prepared assets. Inference runs through the Core AI Swift bridge; the requirements also include `coreai-core` (Core AI's Python authoring package), which an M5 uses once to extract its function set from the M6/M5 packages ([below](#8-bit-attention-for-m6-and-m5-in-one-download-research-build)). Conversion and quantization have additional dependencies, including research patches described in [ENVIRONMENT.md](docs/ENVIRONMENT.md). An import check is not full-model or clean-environment validation; see [validation records](docs/VALIDATION.md).

## 2. Download the model and drafter

Start with release 0.3, the Super Adapter (Forge C1). The release 0.2 bundle below also runs on the M5 family and is the one steps 3 and 4 use as `FORGE_BUNDLE`.

### Release 0.3: the Super Adapter (Forge C1, M6, up to 96K)

Model files: **[anemll/anemll-forge-qwen3.8-27B-96K-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1/tree/main)**: [Core AI packages](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1/tree/main/coreai/m6-96k-dec8ts-c1), [DFlash2 drafter](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1/tree/main/drafter/c1_jobB_gptq), and [tokenizer/config/embeddings](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-96K-C1/tree/main/model).

Release 0.2's 3-bit weights, unchanged, with the harness-hub [Super Adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter) fused into the fp16 low-rank correction factors (attention rank 64, MLP rank 32), and a drafter re-distilled on the adapted model. The same Core AI packages serve two runtimes: this branch runs them on the Neural Engine alone, and the research branch [`v8-gpu-ane-prefill`](https://github.com/Anemll/anemll-forge/tree/v8-gpu-ane-prefill) runs them as the Neural Engine + GPU hybrid ([release 0.3](#release-03-three-ways-to-run-it)). Each package holds two 4-layer chunks; `--ctx` keeps only the ANE-only entries up to the cap (none of the hybrid entries), so a 16K cap compiles in about 5 minutes. `forge.py download` fetches only what the ANE-only runtime needs (Core AI packages, drafter, tokenizer/config/embeddings, licence documents; not the hybrid's GPU tables and code) and checks every file against the repository's `release.json`. **M6 only for now:** the packages use the M6's FP8 attention and carry no M5 function set (the release 0.2 bundle below does); M5 support for C1 is planned after this release; on an M5, `forge.py compile` and the server stop with that message before compiling anything.

```sh
export FORGE_C1="$HOME/Models/anemll-forge-qwen3.8-27B-96K-C1"

python forge.py download \
  --repo anemll/anemll-forge-qwen3.8-27B-96K-C1 \
  --revision main --runtime coreai --output "$FORGE_C1"

python forge.py compile --ctx 16K --build "$FORGE_C1/coreai/m6-96k-dec8ts-c1" \
  --draft "$FORGE_C1/drafter/c1_jobB_gptq/dflash2_lut4_gptq_nohead.aimodel"

MODEL="$FORGE_C1/model" BUILD="$FORGE_C1/coreai/m6-96k-dec8ts-c1" \
DRAFT="$FORGE_C1/drafter/c1_jobB_gptq/dflash2_lut4_gptq_nohead.aimodel" \
DRAFTER="$FORGE_C1/drafter/c1_jobB_gptq" \
CTX=16K bash scripts/qwen38_server.sh start
```

Measured on the M6 (30 Nov 2026, macOS 27.3, 32 GB): deriving the 16K copy 203 s, compiling it with the drafter 5 min 08 s, a cached start about 1 s; decode at the 8K entry 60.7 tok/s on a short code reply (7.0 tokens per verify) and 48.1 tok/s on step-by-step arithmetic. Accuracy on the generic KL-512 chat trace (8K entry, 40,023 positions, against BF16 Qwen3.8-27B without the adapter): mean KL 0.0761, top-1 agreement 90.3 %, against 0.0518 and 91.9 % for release 0.2. C1's training targeted agent sessions (on held-out ones its KL to BF16 + adapter is 0.360, against 0.625 for the exact adapter on the release), so it trades some distance on generic chat for its agent behaviour. On a second M6 with 24 GB, from the repository as downloaded: compile 4 min 09 s, KL-512 output arrays byte-identical to the first Mac's and the same replies token for token.

### Release 0.2 bundle (M6 and M5, up to 64K)

Model files: **[anemll/anemll-forge-qwen3.8-27B](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main)**: [Core AI target](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main/coreai), [DFlash2 drafter](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main/drafter), and [tokenizer/config/embeddings](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main/model).

**Model update (10 October 2026, release 0.2):** the published target packages use three-bit MLP weights and online token-mixer rotations fitted with GPTQ and QAT, with the faster ANE graph, transposed FP16 keys and INT8 values. The matching output head and DFlash2 package were also rebuilt; download the complete pair into a new directory. Both M6 and M5 function sets ship in the bundle. Prepared context entries are **8K, 16K, 32K, 48K and 64K**. The first start compiles the new packages once. The server startup line and `/health` report the loaded release, graph and cache format. The [4 October revision `1192a9c`](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/1192a9c83d1b3e7ad76602ed6ec6d05e6852cad2) retains release 0.1 weights; the older [`cd7dfc6`](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/cd7dfc605ccad091b961f7788939c30d01c3793e) has selectable FP16/V8 packages with the earlier graph.

Use the helper to download the complete matching pair and verify its file inventory:

```sh
export FORGE_BUNDLE="$HOME/Models/anemll-forge-qwen3.8-27B"

python forge.py download \
  --repo anemll/anemll-forge-qwen3.8-27B \
  --revision main --runtime coreai --output "$FORGE_BUNDLE"

python forge.py quick-test \
  --bundle "$FORGE_BUNDLE" --runtime coreai --check-only
```

The helper resolves `main` to a Hub commit, downloads the target, drafter, tokenizer/config, embeddings, and license/provenance documents, and verifies hashes. Use a full Hub commit instead of `main` for reproducible runs. If access requires authentication, use `hf auth login` with your own account. Keep the bundle layout intact; original BF16 weights and Core ML model packages are unnecessary for this inference path. See the [download and bundle guide](docs/HUGGING_FACE.md).

When upgrading an existing download, choose a **new output directory**, for example `export FORGE_BUNDLE="$HOME/Models/anemll-forge-qwen3.8-27B-v8"`, before running the download and quick-test commands. The helper rejects an output directory containing a different release inventory. A runtime flag cannot add V8 inputs to an older FP16-only model package.

### Check an installed bundle for updates

```sh
python scripts/check_update_model.py --bundle "$FORGE_BUNDLE"
```

This fetches only the latest release inventory, compares model, tokenizer and matching drafter hashes, and reports whether model files or only release metadata changed. It prints a download command pinned to the checked Hub commit with a new output directory. It does not replace the installed model or restart the server. `--bundle` defaults to `FORGE_BUNDLE`, then `~/Models/anemll-forge-qwen3.8-27B`; `--repo` and `--revision` select another repository or release. Add `--json` for scripts: completed checks exit 0, and failed checks exit 1. This is an inventory comparison; use `forge.py quick-test --check-only` to verify local file integrity. After downloading, test the new bundle, stop the server, and switch `FORGE_BUNDLE` to the new directory before restarting.

### Long context (release 0.2.1, M6)

For contexts above 64K, use the 192K packages of release 0.2.1 (same weights, M6 only). They live in their own repository with their own layout, so download them with `hf` (installed with `huggingface_hub`) rather than `forge.py download`. Then compile for the context you need and start with the same `CTX`: `--ctx` compiles only the entries up to that cap, so a quick 16K test compiles in about 9 minutes instead of 2 h 11 min for all entries up to 192K.

```sh
export FORGE_192K="$HOME/Models/anemll-forge-qwen3.8-27B-192K"
hf download anemll/anemll-forge-qwen3.8-27B-192K \
  --local-dir "$FORGE_192K" --exclude "drafter/gu2a3/*"

# once per cap and macOS version (Ctrl-C keeps finished packages; rerun to resume)
python forge.py compile --ctx 16K --build "$FORGE_192K/coreai/m6-192k" \
  --draft "$FORGE_192K/drafter/all3/dflash2_lut4_gptq_nohead.aimodel"

MODEL="$FORGE_192K/model" BUILD="$FORGE_192K/coreai/m6-192k" \
DRAFT="$FORGE_192K/drafter/all3/dflash2_lut4_gptq_nohead.aimodel" \
DRAFTER="$FORGE_192K/drafter/all3" \
CTX=16K bash scripts/qwen38_server.sh start
```

For longer contexts, use `--ctx 64K`, `96K`, `128K` or `192K` with the same `CTX`; 128K is the comfortable maximum on a 32 GB Mac. Each cap is a one-time compile and about 10 GB more disk in `~/.anemll-forge/builds/`; without a capped build for its `CTX`, the server uses the full download and compiles every entry on its first start. Start the server with the same Python that compiled (the compile cache is per Python executable). Up to 64K, the release 0.2 bundle above is faster and also runs on the M5 family. Why per-context builds, memory, speed per context and drafter choice: [release 0.2.1 notes](docs/RELEASE_NOTES_v0.2.1.md).

## 3. Run a quick inference test

Before starting a persistent server, test the target/drafter pair:

```sh
python forge.py quick-test \
  --bundle "$FORGE_BUNDLE" --runtime coreai --ctx 16384 \
  --prompt "The capital of France is" --tokens 16 \
  --report "$HOME/forge-smoke-report.json"
```

This loads both models and exercises speculative propose/verify/accept generation. The integrity-only check above does not run inference. A successful short smoke test checks basic execution; it does not establish sustained throughput or model quality.

## 4. Start the server and test the API

```sh
python forge.py serve --runtime coreai \
  --model "$FORGE_BUNDLE/model" --build "$FORGE_BUNDLE/coreai" \
  --ctx 16384 --host 127.0.0.1 --port 8765
```

The server discovers the matching sibling `drafter/` and enables DFlash2 by default. `--build` names the build directory; it does not rebuild anything. To force a fresh ANE compile of every target and drafter package (for example after changing the compile mode, or when a cached package misbehaves), recompile first, then start the server as above:

```sh
python forge.py compile --build "$FORGE_BUNDLE/coreai" --force
```

Wait for the serving message, then test from another terminal:

```sh
curl --fail http://127.0.0.1:8765/health
curl --fail http://127.0.0.1:8765/v1/models
curl --fail http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-27b-ane","messages":[{"role":"user","content":"Explain vector quantization in one sentence."}],"max_tokens":64,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}'
```

Main startup options ([all options, defaults and request fields](docs/SERVER.md)):

| Option | `forge.py serve` | Wrapper variable | Default |
| --- | --- | --- | --- |
| Context cap (an entry in the build's manifest) | `--ctx` | `CTX` | `16384` |
| KV cache format | `--kv-cache-dtype` | `KV_CACHE_DTYPE` | `auto` (the build's default) |
| Speculative drafter | `--draft PATH`, or `--plain` to disable | `DRAFT` | the bundle's `drafter/` |
| Listen address and port | `--host`, `--port` | `BIND_HOST`, `PORT` | `127.0.0.1`, `8765` |
| Thinking for Pi's compaction (context-summary) requests | `--summary-think` keeps the client's setting | `SUMMARY_THINK=1` | off ([why](#pi-compaction-runs-without-thinking)) |

Requests choose their generation settings. Defaults: thinking off (`chat_template_kwargs.enable_thinking`); temperature 0.7, top_p 0.8, top_k 20 without thinking and 1.0, 0.95, 20 with it, following the Qwen3.8 model card; `max_tokens` 4096; `presence_penalty` 0. Speculative decoding keeps the target's sampling distribution. The card's `presence_penalty` 1.5 for non-thinking chat penalizes every repeated token and is usually unhelpful for code ([DFlash2 sampling plan](docs/research/DFLASH2_SAMPLING_PLAN.md)). Server-wide defaults such as `--think`, `--max-tokens` and `--presence` are flags of `scripts/qwen38_server.py`, not of `forge.py serve`; see [changing a server-wide default](docs/SERVER.md#changing-a-server-wide-default).

The API supports chat completions, streaming, and tool calls. It has no authentication and defaults to loopback. Use one inference client at a time; run the standalone smoke test before the server, rather than concurrently with it. Stop with Ctrl-C. `--plain` is a slower target-only diagnostic; it is not the recommended coding-session configuration.

`--ctx` limits the available fixed-shape context ladder. The runtime selects larger prepared ANE entries as needed, resizes and copies the cached KV prefix, and preserves recurrent state. See [speculative decoding and context expansion](docs/SPECULATIVE_DECODING.md#how-ane-context-expansion-is-implemented) for capacity, memory, and compilation costs.

### Optional wrapper and larger contexts

`scripts/qwen38_server.sh` wraps the same `forge.py serve` command with `start`, `stop`, `restart`, `status`, `check`, and `log` subcommands. Before loading models or stopping a server for restart, it validates the checkpoint, context, and target/drafter pairing and checks that the Swift bridge library exists, can load, and has the expected ABI. If the bridge check fails, run `bash coreai/swift_bridge/build.sh` from this checkout. The release server requires the Swift bridge for the target and drafter.

The wrapper reads `FORGE_BUNDLE` (default `~/Models/anemll-forge-qwen3.8-27B`), `MODEL`/`BUILD`, `CTX` (a number or a size such as `16K`, `64K` or, with the release 0.2.1 packages, `128K`), `KV_CACHE_DTYPE`, `PORT`, `BIND_HOST`, `DRAFT`/`DRAFTER`, `PY`, `LOG`/`PIDFILE`, `PI_SYNC`/`PI_DIR` and `START_WAIT_S` from the environment ([defaults](docs/SERVER.md#startup-options)):

```sh
scripts/qwen38_server.sh start              # CTX defaults to 16384
CTX=64K scripts/qwen38_server.sh restart    # grow the ladder up to the 64K entry
scripts/qwen38_server.sh status             # pid + /health
scripts/qwen38_server.sh log                # follow the server log
```

Startup prints the loaded graph (`target graph: GDN_FAST=… ATT_BLOCK=… | build <path>`) and the KV format, then reports completed target chunks and elapsed time. On a first start it also shows every `[ANE compile]` line: packages still to compile, the estimate, per-package progress and time left, and options that compile faster. The wrapper keeps watching until the server is serving (`START_WAIT_S`, default 7200 seconds). Ctrl-C only stops watching: the server keeps starting in the background, already compiled packages stay cached, and a later `start` resumes the compile. Use `status` and `log` to check readiness, then sync the Pi profile with the command below if needed. `python forge.py compile --build "$BUILD"` compiles a build without starting the server; add `--force` to recompile every package.

The wrapper manages only verified processes recorded in its PID file and their matching server children. Separate instances need distinct ports and `ANEMLL_FORGE_STATE` directories (or `PIDFILE`/`LOG` paths). Stop a foreground `forge.py serve` session with Ctrl-C. `restart` keeps the previous log as `<log>.prev`.

The prepared manifest advertises 8K–64K entries; the largest usable capacity is 65,472 rows. A 64K session used roughly 25 GB for the target plus drafter in the recorded M6 experiments; validate memory on your setup and run the smoke test before starting a persistent server.

### INT8 V cache and FP16 fallback

The Core AI server supports **FP16 K with INT8 V** through `--kv-cache-dtype v8`, or `KV_CACHE_DTYPE=v8` in the wrapper. This requires target packages exported with V8 inputs and token/head scales; older FP16-only bundles cannot be switched by a runtime flag. `auto` (default) reads the selected build's manifest, while explicit `fp16` or `v8` rejects a mismatched build before loading or stopping a server. `/health` reports the active cache format. V8 remains a research option with bounded quality validation.

A plain conversion from this branch now produces V8-only packages (`_kvv8`). A `--kv-cache-dtype both` conversion contains both formats in shared-weight packages and defaults to V8; it compiles about 1.5 times longer on first start. The server's `auto` mode follows the manifest's declared default, so no precision override is needed for a new V8-default build. Select `fp16` or `v8` explicitly at startup using the same `BUILD` path; conversion can retain an FP16 default with `--kv-cache-default fp16`. Existing FP16-only bundles remain compatible. Changing formats requires a restart with an empty cache; existing prompt values are never reinterpreted in a different format.

```sh
# With the updated selectable bundle, auto uses its V8 default.
CTX=64K scripts/qwen38_server.sh restart
curl --fail http://127.0.0.1:8765/health  # kv_cache_dtype should be "v8"

# Select the FP16-cache baseline from the same bundle.
KV_CACHE_DTYPE=fp16 CTX=64K scripts/qwen38_server.sh restart
```

For a separately converted target, set `BUILD="$V8_BUILD"` and `DRAFT="$FORGE_BUNDLE/drafter/dflash2_lut4_gptq.aimodel"`. The matching tokenizer/model assets and drafter are still required.

Prefill, decode and DFlash2 verification emit FP16 new rows. The host compresses only committed V rows; keys stay FP16. Growth copies V codes and their scales together, and restore uses the same position masks and recurrent-state snapshots. Paired full-server prefill and three-repeat decode measurements completed at 8K, 16K, 32K, 48K and 64K on M6. On one synthetic workload, observed decode throughput changes ranged from −3.1% at 8K to +23.9% at 64K, including speculative acceptance differences. Compiled-model KL-512 was nearly unchanged on a short 64-sequence trace; long-context quality remains unmeasured. See [V8 conversion, measured throughput and validation](docs/KV_CACHE_V8.md).

### Faster ANE graph (conversion default)

Two exact graph changes make the target faster on the M6 ANE without changing weights, cache formats or the runtime. `GDN_FAST=1` rewrites the Gated DeltaNet core: a closed-form triangular solve for the chunkwise delta rule's UT transform (background: [DeltaNet Explained, Part II](https://sustcsonglin.github.io/blog/2024/deltanet-2/)), a native depthwise conv1d and one fewer state matmul per prefill sub-chunk. `ATT_BLOCK=2048` / `ATT_BLOCK_PREFILL=4096` compute attention over the KV history in narrower tiles. Both are the converter defaults, together with a V8-only cache, and the published packages use them since revision `1192a9c`; `GDN_FAST=0 ATT_BLOCK=16384` rebuilds the release graph.

Measured on M6 against the release graph (complete target and head, V8 cache):

| Context entry | Verify call | 64-row prefill call |
| --- | --- | --- |
| 8K | 113.1 → 91.5 ms (−19%) | 284.5 → 202.8 ms (−29%) |
| 32K | 144.8 → 108.1 ms (−25%) | 412.6 → 285.1 ms (−31%) |
| 64K | 190.3 → 131.5 ms (−31%) | 603.4 → 394.1 ms (−35%) |

With DFlash2, server cold prefill was 26 to 41% faster and decode 21 to 25% faster at 32K to 64K on a synthetic coding workload (measured on a two-format build with the same changes; the default build's per-call times are lower still). Compiled KL-512 against BF16 is unchanged (mean 0.18427 → 0.18417), and a 64K long-context check matches the release graph (perplexity 5.0686 → 5.0673). The first start compiles in about 23 minutes, like the release graph. Check what a server loaded with its startup line or `curl -s localhost:8765/health` (`target_graph`). Details, method and limits: [M6 compute acceleration](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md). An 8-row verifier remains the fastest end to end ([verifier block length](docs/verifier_len.md)).

### 8-bit attention for M6 and M5 in one download (research build)

The published packages run most of the attention in 8-bit. **C2T** (M6) computes the
scores in INT8 and the softmax probabilities, softmax sum and PV probabilities in FP8 (attention activations at run time; the model
weights are the same in every build), and stores the key cache transposed
(head dimension x token) so the ANE no longer transposes every key tile before QK. Its conversion settings are
`ATT_INT8MM=s8,s8b,sm8,pvf8`, `ATT_S8_UNIT=ATT_S8B_UNIT=0.25` and `KV_KEYS_T=1`; quality matches the V8 build
(KL-512 against BF16 0.1838 against 0.1842; 64K perplexity 5.0685 against 5.0673). Whole server on M6 against
[Splash](https://github.com/incoai/splash) on the GPU (UD-IQ3_XXS GGUF), same benchmark, whole-machine power:

| Context | Prefill tok/s, C2T / Splash | Decode tok/s, C2T / Splash | Energy per prompt token | Energy per generated token |
| --- | --- | --- | --- | --- |
| 8K | 306 / 311 | 60.8 / 54.2 | 31% less | 47% less |
| 32K | 275 / 272 | 54.5 / 52.0 | 29% less | 42% less |
| 64K | 237 / 231 | 47.9 / 48.7 | 33% less | 41% less |

These runs used the first release's weights, and Splash's model file was closer to BF16 on the same KL-512 (0.163 against 0.184).
Release 0.2's weights reverse that (0.052 against 0.163) at prefill within 2 to 3% of these numbers. Details: [M6 compute acceleration](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md).

**M5.** The M5 ANE compiler does not support FP8: C2T's attention fails to compile there and Core AI runs the chunk
on the GPU at about 2 s per call. The M5 instead runs C2T with FP16 in place of FP8 (INT8 scores and transposed keys
kept), which compiles for the ANE and is faster than today's V8 on an M5 Max (prefill +1.2% at 8K to +7.4% at 64K,
decode +3.7 to +8.2%). Both function sets ship in **one package**: exporting with `ATT_INT8MM_M5=s8,s8b` adds an M5
copy of every entry that shares the weights, so the download does not grow. Core AI compiles a package as a whole and
an FP8 function would fail the whole M5 compile, so on first start an M5 derives its own build once: every chunk with
only its M5 functions, written to `$ANEMLL_FORGE_STATE/builds/` (the download is not modified; about 20 s for the
16 chunks on an M5 Max, and one more copy of the chunks, about 10 GB, on disk), then compiled as usual. Deriving needs
the Core AI authoring package `coreai-core`, included in `requirements-inference.txt`. The M6 uses the package as it is. The startup
line names the attention the loaded build uses, for example
`8-bit attention: INT8 scores (step 1/4), FP8 softmax (...), FP8 PV probabilities` on M6 and `INT8 scores (step 1/4)` on M5.

### Pi compaction runs without thinking

When a Pi session nears its context limit, Pi sends a separate request that summarizes the conversation, with the
session's thinking level. With thinking on, the model first reasons for thousands of tokens (about 5,900 in one
recorded session: 3.5 minutes on M6) before it writes the summary, and the summary request discards the server's
cached prompt, so the session waits for a cold prefill plus the reasoning. The server now recognizes these requests by
Pi's fixed summarizer system prompt and runs them **without thinking**, with the non-thinking sampling defaults. On
Pi's own request for a 27.9K-token session (M6, C2): 260 s with thinking against 181 s without, both summaries with
Pi's full section layout. Without thinking the model tends to keep more detail: in one long session the updated
summary ran to 14.7K tokens (422 s), so the next compaction comes sooner. The log shows
`thinking off (context-summary request; --summary-think keeps thinking)` for each such request; `--summary-think`
(wrapper: `SUMMARY_THINK=1`) restores the client's setting.

## 5. Apply the Pi configuration patches

The supplied Pi changes configure the local provider, Qwen thinking/tool replay, sampling, and 16K context compaction. **Pi 0.87.1 already supports these settings; no Pi source-code patch is required for this version.** Install that version into a dedicated directory:

```sh
export FORGE_PI_ROOT="$HOME/.local/share/anemll-forge/pi"
npm install --prefix "$FORGE_PI_ROOT" @earendil-works/pi-coding-agent@0.87.1
export PATH="$FORGE_PI_ROOT/node_modules/.bin:$PATH"
export PI_MODULES="$FORGE_PI_ROOT/node_modules"

node examples/pi/validate_pi.mjs
```

Apply the supplied configuration to a new profile. `mkdir` intentionally fails if that profile already exists; choose a new directory or merge changes into an existing profile yourself:

```sh
export PI_CODING_AGENT_DIR="$HOME/.pi-forge"
mkdir "$PI_CODING_AGENT_DIR"
cp examples/pi/models.json examples/pi/settings.json "$PI_CODING_AGENT_DIR/"
export PI_LIVE_THROUGHPUT_DIR="$PI_CODING_AGENT_DIR"

pi --offline --list-models qwen38
```

If the server runs with a larger `--ctx`, update the declared window and compaction point so Pi sends at most what fits. `scripts/qwen38_pi_config.py` edits only the `ane-qwen38/qwen38-27b-ane` entry of a profile (backing up the previous files as `*.prev-qwen38`):

```sh
python scripts/qwen38_pi_config.py --ctx 65536 --pi-dir "$PI_CODING_AGENT_DIR" --build coreai
```

`--pi-dir` defaults to `~/.pi/agent`. The helper accepts the prepared 8K/16K/24K/32K/48K/64K windows, validates both profile files before writing, preserves unrelated settings, and uses atomic file replacements with backups and rollback on write failure. It sets `contextWindow`, `maxTokens` (`clamp(ctx/4, 2048, 16384)`) and the per-model compaction override (`reserveTokens`, `keepRecentTokens`). Reopen `/model` in Pi to reload models.json, and restart Pi after changing compaction settings. `scripts/qwen38_server.sh` runs this sync after startup reaches the serving message unless `PI_SYNC=0`.

With the server running, enter the project you want Pi to edit and start a fresh session:

```sh
cd /path/to/your/coding-project
pi --offline --provider ane-qwen38 --model qwen38-27b-ane --thinking off
```

Start with a small edit and check its diff/tests. The profile declares **16,384 total context tokens and up to 4,096 output tokens**; instructions, tools, retained reasoning, and output share that context. Use low thinking when needed. See [Pi setup, thinking budgets, and compaction](docs/PI_CODING.md), including the optional live throughput extension. `--offline` disables Pi startup network operations, not requests to the local server or network access by coding tools.

For Droid, see the [ANE Qwen reasoning configuration example](docs/DROID_CODING.md). Its fixed High preset targets a 64K server and must be merged with existing Droid settings.

## Rebuild the Core AI packages from the quantized weights

The quantized export behind the published packages is on Hugging Face: **[anemll/anemll-quantized-qwen3.8-27b-for-CoreAI](https://huggingface.co/anemll/anemll-quantized-qwen3.8-27b-for-CoreAI)** (18 GB). It holds the quantized `mix25in_mixr_lr64mix` layers and LM head and the quantized DFlash2 drafter, plus the small BF16 tensors, configuration and tokenizer the converter also reads, so a rebuild of the target and the drafter needs neither original checkpoint (52 GB and 3.6 GB). The drafter derives from [ProCreations/Ternary-Bonsai-2-27B-DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2); that repository's card credits it and its upstream donors. Its [EXPORT.md](release/huggingface-export/EXPORT.md) gives the conversion environment (`requirements-conversion.txt`), the export command for the published packages and variants, and a check that the converter receives the published weights exactly (`scripts/qwen38_weights_digest.py`, `--drafter` for the drafter). `scripts/qwen38_small_checkpoint.py` extracts those small tensors from an original checkpoint.

## Research, evaluation, and limitations

The repository includes mixed-bit GPTQ, scalar/vector LUT quantization, per-channel scaling, online rotations, low-rank corrections, calibration and KL evaluation, Core ML/Core AI conversion, and the speculative runtime. It also preserves failed experiments and compiler/ANE findings from the original research, with source provenance recorded in [docs/provenance.json](docs/provenance.json).

KL divergence is the current distributional-fidelity evaluation; it does not establish coding or reasoning capability. An [M6 NIAH retrieval pilot](docs/research/NIAH_PILOT_2026-10-03.md) passed exact match at four paired FP16-KV/V8 placements, but has one trial per case and is not an official RULER score. M6 full-server prefill and decode measurements for the V8 option are recorded in the [KV-cache quantization research report](docs/research/KV_CACHE_QUANTIZATION_2026-10-02.md), and those for the faster graph in the [M6 compute acceleration report](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md), including context sizes, sampling, acceptance, timing boundaries and validation limits. Historical measurements are labeled separately from downloaded-release validation. Treat this as research software and review the documented numerical, placement, compilation, and memory limitations.

- [Quantization overview and implementation](docs/QUANTIZATION.md)
- [Quantization → conversion → inference workflows](docs/WORKFLOW.md)
- [DFlash2 integration and correctness](docs/SPECULATIVE_DECODING.md)
- [V8 cache setup and conversion](docs/KV_CACHE_V8.md) and [KV-cache quantization research trace](docs/research/KV_CACHE_QUANTIZATION_2026-10-02.md)
- [M6 compute acceleration](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md) (faster DeltaNet and attention graph, compile cost), [verifier block length](docs/verifier_len.md) and the [DFlash2 sampling plan](docs/research/DFLASH2_SAMPLING_PLAN.md)
- [ANE HWX and MLIR analysis](docs/ANE_HWX_MLIR_ANALYSIS.md): reading the compiled ANE program, 8-bit (INT8 / FP8) fusion rules, validating quantized or fused graphs
- [Techniques and limitations](docs/TECHNIQUES.md)
- [Session lessons and troubleshooting](docs/SESSION_LESSONS.md)
- [Quality benchmark plan](docs/BENCHMARK_PLAN.md)
- [Serving-session performance analysis](docs/PERFORMANCE_SESSION.md)
- [Experiment guide](docs/EXPERIMENTS.md) and [M3U pipeline archive](pipelines/m3u/README.md)
- [Release checklist](docs/RELEASE.md) and [validation records](docs/VALIDATION.md)

## Contributing

Bug reports, documentation improvements, reproducible experiments, and focused pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, validation, benchmark reporting, and handling sensitive trace data.

## License and attribution

Independently authored ANEMLL Forge code and documentation are licensed under **[MIT](LICENSE)**. Third-party code and assets retain their applicable upstream licenses and notices.

The **Qwen-derived model artifacts follow Alibaba Cloud / Qwen's upstream Apache 2.0 license and redistribution requirements**; they are not relicensed under MIT. The bundle preserves the [Qwen license](release/huggingface/LICENSE), [attribution notice](release/huggingface/NOTICE), and [modification record](release/huggingface/MODIFICATIONS.md). The DFlash2 drafter carries its own upstream license and notices. Read [model attribution and redistribution requirements](docs/ATTRIBUTION.md). This is an independent ANEMLL project; no endorsement by Qwen, Alibaba Cloud, the drafter authors, or Apple is claimed.
