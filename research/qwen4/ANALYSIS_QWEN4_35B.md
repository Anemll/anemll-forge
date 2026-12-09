# Qwen4-35B-A3B Analysis & Initial Port Design (A20 Pro / M6: ANE + GPU + NEON + SSD)

**Target model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Qwen4MoeForConditionalGeneration` / `qwen4_moe_text`, Apache 2.0)  
**Branch / Worktree:** `qwen4-35B`  
**Verified against:** Official `config.json` & `model.safetensors.index.json` (`113.65 GB` BF16, `1,466` tensors across 33 shards).

---

## 1. Verified Model Schema (from `config.json` + `model.safetensors.index.json`)

| Parameter | Verified Value | Engineering Impact |
| --- | --- | --- |
| `num_hidden_layers` | `40` (`10 × [3 GDN + 1 QSA]`) | 30 GDN (`layers.0,1,2,4,...`) + 10 QSA (`layers.3,7,...,39`) |
| `hidden_size` | `2048` | Exact multiple of 512 (clean block-512 Hadamard) |
| `vocab_size` | `248,320` (`tie_word_embeddings: false`) | `embed_tokens` `1.02 GB` FP16 (`mmap`); `lm_head` `0.26 GB` LUT4 |
| `num_experts` / `num_experts_per_tok` | `256` routed / `top-8` (`moe_intermediate_size: 512`) | `3.15M` params/expert; `32.21B` routed total; `1.01B` active/tok |
| `shared_expert_intermediate_size` | `512` (+ `shared_expert_gate`) | `0.126B` always-active dense shared experts across 40L |
| GDN (`linear_attn`) | `16` K-heads, `32` V-heads, `d_k=d_v=128`, `conv_k=4`, `mamba_ssm_dtype: float32` | State = `32×128×128` = `1.0 MB` FP16 / `2.0 MB` FP32 per L → **`30–60 MB` total** |
| QSA (`self_attn`, 10L) | `16` Q-heads, `2` KV-heads (`8:1` GQA), `head_dim=256`, `partial_rotary_factor=0.25`, `output_gate_type: sigmoid` | `kv8` INT8 cache = **`10.2 KB/tok`** (**3.2× smaller** than Qwen3.8-27B!) |
| QSA Block Indexer | `indexer_n_heads=4`, `indexer_kv_heads=1`, `indexer_head_dim=128`, `indexer_compress_ratio=4`, `indexer_budget=2048` | Caps attention at `512` blocks (`2,048` tok) + tail up to **1M context** |
| Hyper-Connections (`hc_*`) | `hc_count=4`, `hc_lowrank=256` (`attn_hyper_connection`, `mlp_hyper_connection`, final `hyper_connection_mixer`) | 4 parallel streams (`4×2048`); keep Sinkhorn-Knopp + `hc_norm` in FP32 |
| Engram / PLE (`layers.1.ple.*`) | `ple_layer_ids=[2]` (1-indexed → **`layers.1`** in weights!), `ngram_size=3`, `heads_per_ngram=8`, `ple_embed_dim=2048`, `ple_conv_kernel_size=4`, `split_ngram_parts=128`, `ngram_vocab_size_base=10,000,000` | `20.48B` params (`[128, 160,003,584]`), 16 rows/tok (`1.1–4.0 KB/tok`); prefetch during Layer 0 |
| MTP (`mtp.*`) | `mtp_num_hidden_layers=1`, `layer_types=["full_attention"]`, `mtp_use_dedicated_embeddings=false` | **Only 1 QSA + MoE layer (~0.85B params)** → `~220 MB` at `2x16` VQ; shares `embed_tokens` + `lm_head` |
| Vision (`model.visual.*`) | 27-layer ViT (`hidden=1152`, 333 tensors) | Strip for text-only initial Forge port |

---

## 2. Existing Qwen4 Implementations, Quants & Quantization Policies to Reuse First

Before building a custom Forge `2x16` VQ format, reuse our own existing repos + upstream Qwen4 baselines:

### 2.1 Reusable Anemll & Upstream Repositories
| Repo | Existing Assets Directly Reusable for Qwen4-35B-A3B |
| --- | --- |
| [`Anemll/anemll-flash-llama.cpp`](https://github.com/Anemll/anemll-flash-llama.cpp) | `tools/flashmoe-sidecar/`: `qwen38_prepare.py`, `flashmoe_sidecar.py`, `flashmoe_em_sidecar.py`, `flashmoe_cache_estimator.py`, `flashmoe_bin_oracle.py`, `flashmoe_prefetch_oracle.py`, `export_dense_gguf.py`, `convert_affine_2bit_pack.py`, `--slot8` fused Metal routed MoE |
| [`Anemll/ds4-qwen`](https://github.com/Anemll/ds4-qwen) | `ds4_qwen4.c/.h`, `ds4_ssd.c/.h`, `ds4_metal.m` — already includes **demand-paged PLE sidecar** (`bd7061b`, `881c678`), double-buffered Metal TensorOps Q4_K/MXFP4 kernels (`a30ed07`, `ef44acd`), and tile-max prefiltered top-k (`44fb985`) |
| [`Anemll/ds4-ssd`](https://github.com/Anemll/ds4-ssd) | Battle-tested SSD bank lessons: direct `mmap` records (`c3eb71e`), prefill-to-decode L1 cap (`4d0907a`), and documented negatives on decode prefetch / OS-cache warmup (`0c8f143`, `d925f0b`) |
| [`antirez/ds4`](https://github.com/antirez/ds4) (upstream) | Full Qwen4-35B-A3B bring-up (`docs/QWEN4_35B.md`): 40 trunk + 1 MTP, disk-backed PLE, `gguf-tools/qwen4_35b_bf16.py` + `qwen4_35b_quantize.py` (217,088-token / 424-window calibration covering `31,458 / 31,488` expert projections; `69.2 → 79.3 tok/s` on M5 Max) |

### 2.2 Baseline Quant Ladder & Verified ISTA `2.75 bpw` Per-Tensor Allocation
1. **Unsloth Dynamic v3.1 GGUF** (reported whole-model KL vs BF16 with `IQ4_NL` `11.52 GB` PLE):
   - `UD-IQ2_XXS` (`23.4 GB` total): KL `0.1935`, top-1 `84.0%`
   - `UD-IQ2_S` (`25.5 GB` total): KL `0.1312`, top-1 `86.8%`
   - `UD-IQ3_XXS` (`28.7 GB` total): KL `0.0760`, top-1 `90.0%`
   - `UD-Q4_K_M` (`35.2 GB` total): KL `0.0387`, top-1 `93.2%`
   - Standalone PLE shards: `IQ4_NL` (`11.52 GB`, RMSE `0.0758`), `Q5_1` (`15.36 GB`, `0.0377`), `Q8_0` (`21.76 GB`, `0.0053`), `BF16` (`40.96 GB`).
2. **ISTA-DASLab `GSQ-RCO` `IQ2_S` (`2.75 bpw`, `13.39 GB` backbone)** — full tensor list saved at [ista_iq2s_2.75bpw_allocation.txt](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/ista_iq2s_2.75bpw_allocation.txt):
   - **`F32` (never quantize):** ALL norms (`hc_*_norm`, `attn_{q,k}_norm`, `indexer.{q,k}_norm`, `ple_norm_*`, `ssm_norm`), ALL routers (`ffn_gate_inp`, `ffn_gate_inp_shexp`), `ssm_a`, `ssm_conv1d`, `ssm_dt.bias`.
   - **`BF16`:** `attn_k`, `attn_v`, `indexer.{q,k}_proj`, `ple_{conv1d,key,value}`, `ssm_beta_alpha`, `output_hc_{down,up}`, `token_embd`.
   - **`Q8_0`:** ALL 40 layers of **`hc_attn/ffn_{down_inject,up}`** (`338M` params) AND ALL 40 layers of **shared experts** (`126M` params) → `~0.50 GB` total.
   - **`IQ4_XS` / `Q4_K` / `Q5_K`:** Dense mixers (`attn_qkv_gate`, `attn_q`, `attn_output`, `ssm_out`) + `output.weight` (`lm_head`: `Q5_K`). Total protected dense backbone ≈ **`~1.45 GB`**!
   - **Routed MoE (`32.21B`) layer + projection pattern:**
     - `L00–L05`: `gate/up` crushed to **`IQ1_S`/`IQ1_M` (`1.5–1.75 bpw`)**, `down` kept at `IQ2_XXS`/`IQ2_XS`/`IQ2_S`.
     - `L06–L31`: `gate/up` mostly **`IQ2_XXS`/`IQ2_XS`**, **`down`** bumped to **`IQ2_S`/`IQ3_S`**.
     - `L32–L39`: both `gate/up` and `down` elevated to **`IQ3_S`** on sensitive late layers (`L32, L33, L36, L38, L39`).
3. **Mandatory Quantization Guardrails** (`llama.cpp` PR #33685 + Basalt):
   - Protect small control tensors (`ssm_alpha/beta`, `ple_conv1d`, routers, `hc_*`, indexer, PLE projs) — cut Q2_K KL `0.9454 → 0.4581`.
   - Keep activations FP16/BF16 first (weight-only quantization; Basalt showed 4-bit activations hurt MoE).
   - Never double-quantize (quantize Forge `2x16` challenger directly from pinned BF16).
   - Fix PLE at `IQ4_NL` (`11.52 GB`) / `Q8_0` during backbone sweeps (rows are 128-wide); defer MTP (Dec-7 weights) and speculative prefetch until ordinary demand-only decode is verified.

---

## 2.5 Revised Evidence-First Execution Order

1. **Clone/sync `Anemll/ds4-qwen` + upstream `antirez/ds4` Qwen4** and **`Anemll/anemll-flash-llama.cpp`** on M6; bring up Qwen4-35B-A3B and verify outputs/recurrent state across all positions.
2. **Score existing quants** (Unsloth `UD-IQ2_S` / `UD-IQ3_XXS`, ISTA `2.75` / `3.25 bpw`) on a unified held-out code/tool/chat/long-context set with fixed PLE precision.
3. **Capture real Qwen4 router traces** and replay them through `anemll-flash-llama.cpp/tools/flashmoe-sidecar/flashmoe_cache_estimator.py` + `flashmoe_bin_oracle.py` to size wired GPU bank vs OS clean page cache (no assumed hit rates!).
4. **Adapt `ds4-qwen`'s demand-paged PLE + `ds4-ssd` / `anemll-flash-llama.cpp` expert-major sidecar** to Qwen4-35B-A3B and verify byte/logit parity vs GGUF; test iPhone public-API `CoreAI` ANE (disjoint dense `~1.45 GB`) + `Metal`/`CoreAI` GPU (routed MoE) + `pread`/`mmap` coexistence in `CoreAIPhoneTest`.
5. **Build Forge mixed `4x64 / 2x16 / VQ3` (following ISTA's exact protection & `down > gate/up` + `L00-05` low / `L32-39` high pattern) directly from BF16** as a challenger — adopt only if it beats Unsloth IQ2/IQ3 & ISTA 2.75-bpw on the quality × storage × iPhone latency frontier.

---

## 3. iPhone A20 Pro (`6.44–6.98 GB` Cap) & M6 Architecture: `2-bit VQ` + SSD + `ANE + GPU + NEON`

### 3.1 Why `vector 2x16 + pcs` (`2-bit VQ`) Fits All 4 Subsystems Simultaneously

Each routed expert has `3 × 2048 × 512 = 3,145,728` weights (`gate`, `up`, `down`):
- Indices (`4 bits / 2 weights`): `786,432 B` (`768 KiB`)
- 3 codebooks (`16 × 2 × FP16` each): `192 B`
- Per-channel FP16 scales (`(512 + 512 + 2048) × 2 B`): `6,144 B` (`6 KiB`)
- **Total per expert:** **`792.8 KiB`** → padded to **16 KB Apple VM page boundary = `800 KiB` (`819,200 B`)**
- **1 Layer (`256` experts):** `209.7 MB` (`200 MiB`)
- **All 40 Layers (`10,240` experts) on SSD (`moe_2x16.bin`):** **`8.39 GB`** (`7.81 GiB`)
- **Active per decode token (`40L × 8E`):** **`256 MiB` (`262 MB`)**

Hardware alignment across every engine:
- **ANE (`Core AI`, 100% public API, bonded mode 2):** Native palettized `2x16 + pcs` / `VQ3` / `LUT4` for the **disjoint dense static weights only** — no private `_ANEClient`/`aned` APIs and **zero weight sharing** with Metal GPU!
- **Metal GPU / Core AI GPU custom kernels (100% public API):** 64-byte `16 × half2` codebook lives in threadgroup/registers; owns ONLY the **disjoint routed MoE expert slot bank + QSA Top-512 attention + GDN recurrence**. Only `4–16 KiB/tok` activations cross between ANE and GPU.
- **ARM64 NEON:** Note that 16 FP16 pairs occupy **64 bytes** (two 32-byte `vqtbl2q_u8` tables `lut0[16]` + `lut1[16]`, NOT a single 16-byte `vqtbl1q_u8`). In our M6 benchmark, `vqtbl2q_u8` + FP32 accumulation achieved `12.86 ms/tok` (`20.39 GB/s`) with `1.3e-5` max error and `0.7 MB` `phys_footprint` delta over a `7.81 GiB` clean `mmap`.
- **NVMe SSD:** Every expert miss is an **`800 KiB` contiguous sequential read** (avoiding 4 KB QD1 random-IOPS collapse). Note: actual cache sizing must be **trace-driven** (using our local `ds4-ssd` / `mlx-flash-moe` tools) rather than assuming a fixed 85% hit rate, because over-allocating a wired GPU slot bank can starve iOS's clean OS page cache and cause a decode cliff.

### 3.2 Safe iPhone 18 Pro Max (A20 Pro, 12.16 GB RAM, `6.44 GB` Prod Cap) Budget: **`~5.0–5.3 GB` Wired Target**

Targeting **`~5.0–5.3 GB`** wired `phys_footprint` (instead of pushing to `6.0 GB`) leaves **`1.1–1.4 GB` of jetsam safety margin** under iOS's `6.44 GB` production cap *and* leaves **`+1.0–1.4 GB` more free RAM** for iOS's clean OS file page cache (avoiding the `ds4-ssd` GPU-bank-vs-OS-cache decode cliff!):

| Component | NAND Storage | Wired `phys_footprint` | Engine |
| --- | ---: | ---: | --- |
| ANE Dense Backbone (30 GDN + 10 QSA mixers, 40 shared, 40 routers, 80 `hc_*`, `lm_head`; ISTA-protected `Q8`/`BF16`/`LUT4-VQ3`, bonded mode 2) | ~1.2–1.5 GB (+ ~2 GB `aned` cache) | **`~1.20–1.45 GB`** | **Core AI ANE** (public API) |
| `kv8` Cache (24K ctx, 10 QSA L) + GDN FP32 State (30L) | — | **`~0.31 GB`** | **GPU / ANE** |
| Adaptive Hot-Expert GPU Slot Bank (**`3.0–3.3 GB`** = `36–39%` of `8.4 GB` `2x16`, `32–35%` of `9.5 GB` mixed VQ, or `24%` of `13.4 GB` ISTA `2.75 bpw`) | *(from expert sidecar)* | **`~3.00–3.30 GB`** | **Metal / Core AI GPU** |
| Cold Routed Experts (remaining experts) | `8.4–13.4 GB` total sidecar | **`~0.00 GB`** *(clean `mmap` / `pread` ring)* | **NEON / SSD** |
| Engram / PLE (`layers.1`, `20.5B`, 128-wide rows) | `11.52 GB` (`IQ4_NL`) | **`~0.02 GB`** *(clean `mmap`)* | **NEON / SSD** |
| `embed_tokens` (`FP16`, `MappedNPY`) | `1.02 GB` | **`~0.01 GB`** *(clean `mmap`)* | **NEON / SSD** |
| App, tokenizer, prefill/decode staging ring (`100 MiB` pf / `16 MiB` dec) | — | **`~0.25 GB`** | **CPU** |
| **TOTAL WIRED `phys_footprint`** | **~22–28 GB disk** | **`~4.79–5.34 GB`** *(**`1.1–1.65 GB`** margin under `6.44 GB` prod!)* | |

> **Why `3.0–3.3 GB` wired GPU bank can outperform `4.4 GB` on 12 GB iPhone:** Leaving `~5.0–5.3 GB` wired lets iOS keep **`~4–4.5 GB` of clean OS page cache** in the rest of the 12.16 GB RAM (after ~2.5 GB iOS system overhead) without jetsam eviction — absorbing both cold MoE misses and hot PLE pages cleanly. Exact optimal split (`2.0 / 2.5 / 3.0 / 3.5 GB`) will be chosen via **trace-driven replay** in `anemll-flash-llama.cpp/tools/flashmoe-sidecar/flashmoe_cache_estimator.py`.

### 3.3 Dual I/O Modes (Decode vs Prefill)

1. **Decode (Skewed Top-8 Routing):**
   - Observed Qwen4 routing skew: top 50% of experts handle ~89% of activations.
   - `4.32 GB` wired GPU LRU cache (53% of experts) yields **~85–92% GPU hit rate**; only `~25–40 MB/tok` (`32–50` experts) miss to OS page cache / SSD.
   - Overlap: router outputs top-8 → fire async `pread`/`dispatch_io` (or NEON `mmap`) for the 1–2 misses while Metal GPU computes the 6–7 hit experts + shared expert; prefetch Layer 1 PLE (`16` rows) at `t=0` behind Layer 0.
2. **Prefill (`T=256..1024`, Layer-by-Layer Sequential Sweep):**
   - Keep batch activations in RAM (`512 × 4 × 2048 × 2B = 8 MB`).
   - Stream Layer `L`'s `209.7 MB` sequentially in **4 × 52.4 MB** double-buffered chunks (`64` experts/chunk into a reusable `105 MB` Metal ping-pong buffer) while GPU computes grouped MoE GEMM on the prior chunk.
   - `8.39 GB / 2.8 GB/s ≈ 3.0 s` for `512–1024` tokens → **`~170–300 tok/s` prefill on iPhone** with only `105 MB` extra RAM and zero duplicate prefill ANE chunks.

---

## 4. Verified Safetensors Shapes (from `model-00032-of-00033.safetensors` Header)

Range-fetching the safetensors JSON header confirmed exact projection shapes (critical for builder & kernel layout):

- **`self_attn.q_proj.weight`**: `[8192, 2048]` — fused Q (`4096`) + sigmoid output gate (`4096`), matching Qwen3.8-27B.
- **`self_attn.indexer.index_qk_proj.weight`**: `[640, 2048]` — fused index Q (`4×128=512`) + index K (`1×128=128`).
- **`linear_attn.in_proj_qkv` / `in_proj_z` / `out_proj` / `conv1d`**: `[8192, 2048]`, `[4096, 2048]`, `[2048, 4096]`, `[8192, 1, 4]`.
- **`layers.1.ple.key_proj` / `value_proj` / `norm_query`**: `[8192, 2048]`, `[2048, 2048]`, `[8192]`.
- **`attn/mlp_hyper_connection` (`80` sublayers total)**:
  - `input_mix_weight_down`: `[256, 8192]`, `input_mix_weight_up`: `[8192, 256]`, `block_inject_weight`: `[4, 8192]`, `hc_norm`: `[8192]`.
  - **Key discovery:** Across 80 sublayers, mHC is **`338M` dense params** (`676 MB` BF16 / `~127 MB` at `VQ3`). It must be folded into the **ANE/GPU dense sublayer packages** (NOT run on single-threaded CPU NEON, which burned `16.81 ms/tok` in Test 7!).

---

## 5. Measured Apple M6 Micro-Benchmark Results (Full Unique `8.39 GB`, `10,240` Experts)

Measured with [bench_ssd_moe_2x16.m](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/bench_ssd_moe_2x16.m) and [bench_qwen4_dense_qsa.m](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/bench_qwen4_dense_qsa.m) on Apple M6 (`24.96 GiB` Metal working set, `10,240 × 800 KiB = 8.39 GB` unique file, zero wrapping, `F_NOCACHE` cold SSD):

### 5.1 Core Kernels, QSA Sparse Attention (8K–256K), GDN & Dense Backbone
| Test | Measured on Apple M6 | Takeaway |
| --- | --- | --- |
| **Parity** (`2x16 + pcs`) | NEON `1.3e-5`, Metal Decode `5e-6`, Metal Prefill(`M=4`) `2.5e-5` (**PASS**) | Bit-tight FP16 codebook fidelity across CPU & GPU |
| **Clean-`mmap` NEON `vqtbl2q_u8`** (`7.81 GiB` `mmap`) | **`phys_footprint` delta = `0.7 MB`** (`73.2 → 73.9 MB` after 320E); warm parallel-8 = **`12.86 ms/tok`** (`20.39 GB/s`, `77.8 tok/s`) | Proves ~0 MB wired footprint for clean-`mmap` cold experts + fast CPU fallback |
| **Metal Resident MoE (single CB)** | **`T=1` (8E/L = 262 MB): `2.61 ms/step`** (`100.3 GB/s`, `383 tok/s`)<br>**`T=4` MTP (24E/L = 786 MB): `7.14 ms/step`** (`110.2 GB/s`, `392 tok/s` @ 2.8 acc) | Batched GPU MoE reaches >100 GB/s on M6 |
| **QSA 10L (`kv8` + Block-4 Indexer)** | **`8K`**: `1.79 ms` (`0.08 GB`) \| **`32K`**: `1.31 ms` (`0.34 GB`) \| **`64K`**: **`1.20 ms`** (`0.68 GB`) \| **`128K`**: **`1.31 ms`** (`1.35 GB`) \| **`256K`**: **`2.12 ms`** (`2.71 GB`) | Top-512 attention stays flat at **`0.712 ms`** from 128K–256K (**~20× faster** than Qwen3.8-27B @ 64K!) |
| **30L GDN FP32 Recurrence** | **`1.11 ms/tok`** (`113.4 GB/s`; `62.9 MB` state, `125.8 MB` R+W/tok) | Fast & tiny footprint |
| **Full Dense Backbone (`2.284B` params)** | **`T=1` @ 4-bit (`1.14 GB`): `7.64 ms`** (`149.3 GB/s` — 96% DRAM peak; **`~5.73 ms`** @ `VQ3`)<br>**`T=4` @ 4-bit: `13.66 ms`** (**`~10.24 ms`** @ `VQ3`) | Includes 30 GDN + 10 QSA + 40 Shared + 40 Routers + **80 mHC** + `lm_head` |
| **PLE `layers.1` SSD Fetch** (`16 × 4 KiB` random across `8.39 GB`, `F_NOCACHE`) | `QD=1`: `656 µs/tok` → **`QD=16` async: `122 µs/tok` (`0.122 ms`)** | **100% hidden** behind Layer 0 on NVMe SSD |
| **4-Stream mHC (1-thread NEON FP32)** | `15.77 ms/tok` (`0.197 ms`/sublayer for `w_down` alone) | Confirms mHC `down/up` (`338M` params) must run on ANE/GPU (`~1 ms/tok`), keeping only `4×4` Sinkhorn in FP32 |

### 5.2 Real Overlapped Decode Sweep (`MTLSharedEvent` Single-CB vs Per-Layer CB, Full `8.39 GB`)
*(Zipf skew: top-50% = 91%; `*t/s` includes `+6.5 ms/tok` allowance for dense ANE/GPU mixers + shared + head)*

| Cache % | Wired GPU | Hit Rate | SSD Miss / tok | COLD `SharedEv` + NEON | WARM `SharedEv` + NEON | COLD PerLayerCB + NEON |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0%` | `0.0 GB` | `0.0%` | `262.1 MB` | `34.48 ms` (`24.4 t/s*`) | `29.69 ms` (`27.6 t/s*`) | **`13.88 ms`** (`49.1 t/s*`) |
| `25%` | `2.1 GB` | `66.1%` | `88.8 MB` | **`10.65 ms`** (`58.3 t/s*`) | `10.52 ms` (`58.8 t/s*`) | `11.45 ms` (`55.7 t/s*`) |
| **`53%`** *(A20 cap)* | **`4.4 GB`** | **`85.0%`** | **`39.2 MB`** | **`8.85 ms`** (`65.2 t/s*`) | **`8.79 ms`** (`65.4 t/s*`) | `10.98 ms` (`57.2 t/s*`) |
| `75%` | `6.3 GB` | `93.6%` | `16.9 MB` | **`8.39 ms`** (`67.2 t/s*`) | `8.35 ms` (`67.3 t/s*`) | `11.33 ms` (`56.1 t/s*`) |
| `100%` | `8.4 GB` | `100.0%` | `0.0 MB` | `5.86 ms` (`80.9 t/s*`) | **`3.85 ms`** (`96.7 t/s*`) | `7.49 ms` (`71.5 t/s*`) |

**Key Sync Lessons:**
1. **`MTLSharedEvent` single-CB** saves **`2.1–3.6 ms/tok`** across `53%–100%` cache (`53%` drops `10.98 → 8.85 ms`; `100%` drops `7.49 → 3.85 ms`).
2. Skip `SharedEvent` wait/signal on layers with `hit_n == 0` (at `0%` cache, pure parallel `pread + NEON` without empty GPU event barriers hit **`13.88 ms/tok`**, 2.5× faster than signaling empty GPU layers!).

### 5.3 Real Overlapped SSD + Metal Prefill (`8.39 GB` Sequential `F_NOCACHE`, `100 MiB` Staging RAM, Compact FP16)
| Prefill Batch `T` | Avg Tok / Expert (`M`) | Full 40L Time (`8.39 GB`) | Effective SSD Rate | Measured MoE Prefill |
| ---: | ---: | ---: | ---: | ---: |
| `T=128` | `4` | `863 ms` | `9.72 GB/s` | **`148.3 tok/s`** *(SSD-bound)* |
| `T=256` | `8` | `899 ms` | `9.33 GB/s` | **`284.7 tok/s`** *(SSD-bound)* |
| `T=512` | `16` | `1,222 ms` | `6.87 GB/s` | **`419.1 tok/s`** *(+28% over v1 kernel)* |

### 5.4 Complete Measured End-to-End Apple M6 Decode Budget (`64K–128K` Context)
| Profile | Wired RAM (`64K` ctx) | `T=1` Decode (no draft) | `T=4` MTP (`2.8` acc/step) |
| --- | ---: | ---: | ---: |
| **M6 Resident (`100%` `2x16` MoE + `VQ3` dense)** | `~10.0 GB` | **`~10.7 ms/tok` (`~93 tok/s`)** | **`~22–24 ms/step` (`~116–127 tok/s`)** |
| **M6 Resident (`100%` `2x16` MoE + `4-bit` dense)** | `~10.3 GB` | **`~12.6 ms/tok` (`~79 tok/s`)** | **`~26 ms/step` (`~108 tok/s`)** |
| **iPhone-Budget Sim on M6 (`53%` GPU MoE + Cold SSD + NEON)** | **`~6.0 GB`** | **`~16.9 ms/tok` (`~59 tok/s`)** | **`~28–32 ms/step` (`~85–95 tok/s`)** |

---

## 5.5 Real iPhone Duo (`iPhone-A20-Pro`, `iPhone19,4`, Apple A20 Pro, 512 GB TLC NAND, iOS 27.3) Measurements

Measured live on physical **`iPhone-A20-Pro`** via [Qwen4SsdBench](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/ios_bench/Qwen4SsdBench.xcodeproj) (`Zero CoreAI / Zero aned`, full unique `8.39 GB` `10,240`-expert NAND file, auto-unlinked on exit):

- **Device & Real iOS 27.3 Budget:** `iPhone19,4`, `11.30 GiB` usable RAM, `6` CPUs, **`Apple A20 Pro GPU`** (`maxWorkingSet = 8.00 GiB`), real app limit = **`6.50 GiB` (`6.98 GB`)**.
- **Clean-`mmap` ZERO footprint verified on iOS 27.3:** `phys_footprint` `46.7 → 46.5 MB` (**`-0.2 MB` delta** for `7.81 GiB` `mmap` + 320E read); `os_proc_available_memory` `6609.3 → 6609.5 MB`.
- **Real `3.07 GB` Wired Metal GPU Bank (`3,750` experts):** `phys_footprint` `47.2 → 2,972.7 MB`, **`3,683.3 MB` (`3.60 GiB`) still free** (peak across entire run `3,447.4 MB`).

### Real A20 Pro Kernel & Hybrid-Attention Timings
| Subsystem | Measured on `iPhone-A20-Pro` (A20 Pro) | Notes |
| --- | ---: | --- |
| **Parity (`2x16 + pcs`)** | NEON `1.4e-5`, Metal `5e-6` (**PASS**) | Exact FP16 codebook fidelity |
| **Clean-`mmap` NEON `vqtbl2q_u8` (`262 MB`)** | Warm: **`20.86 ms`** (`12.57 GB/s`, `47.9 tok/s`); Cold `mmap`: `166.94 ms` (`1.57 GB/s`) | Direct `F_NOCACHE` `pread` (`59.65 ms`, `4.4 GB/s`) is **2.8× faster** than cold `mmap` page faults! |
| **Metal Resident MoE** | **`T=1` (8E/L = 262 MB): `3.83 ms`** (`68.5 GB/s`); **`T=4` (24E/L = 786 MB): `9.86 ms`** (`79.8 GB/s`) | Strong A20 Pro Metal efficiency |
| **QSA 10L (`kv8` + Block-4 Indexer)** | **`8K`: `1.415 ms`** \| **`24K`: `1.218 ms`** \| **`64K`: `1.339 ms`** | Flat O(1) attention on iPhone up to 64K! |
| **30L GDN FP32 Recurrence (`62.9 MB`)** | **`1.512 ms/tok`** (`83.2 GB/s`) | 72% of A20 Pro DRAM peak |
| **Full `2.284B` Dense Backbone (`LUT4`)** | **`T=1`: `10.98 ms`** (`103.91 GB/s` — **90% of 115.2 GB/s LPDDR5X peak!**; est `3-bit`: **`8.23 ms`**); `T=4`: `24.83 ms` | Includes 30 GDN + 10 QSA + 40 Shared + 40 Routers + 80 mHC + `lm_head` |
| **PLE Layer-1 NAND (`16 × 4 KiB`, `F_NOCACHE`)** | `QD=1`: `982 µs` → **`QD=16` async: `199 µs` (`0.199 ms`)** | **100% hidden** behind Layer 0 on iPhone NAND! |

### Real A20 Pro Overlapped GPU-Hit + NAND-Miss Decode & Prefill (`8.39 GB` Unique File)
| Cache % | Wired GPU Bank | Est. Total Wired | Hit Rate (Zipf*) | NAND / tok | **COLD `F_NOCACHE` + NEON** | WARM OS-Cache + NEON | **Proj. End-to-End `T=1` (`24K–64K` ctx)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0%` | `0.0 GB` | `~1.8 GB` | `0.0%` | `262.1 MB` | **`59.65 ms`** (`4.4 GB/s`) | `54.96 ms` | **`~14.2 tok/s`** (`70.6 ms`) |
| `25%` | `2.1 GB` | **`~3.9 GB`** | `66.4%` | `88.0 MB` | **`26.01 ms`** (`3.4 GB/s`) | `36.68 ms` | **`~27.0 tok/s`** (`37.0 ms`) |
| **`38%`** | **`3.2 GB`** | **`~5.0 GB`** *(safe!)* | `76.7%` | `61.0 MB` | **`15.17 ms`** (`4.0 GB/s`) | `29.32 ms` | **`~34.6–38.3 tok/s`** (`26.1–28.9 ms`) |
| `100%` | `8.4 GB` | *(exceeds iPhone)* | `100.0%` | `0.0 MB` | `5.75 ms` | `4.61 ms` | *(reference floor)* |

*\*Hit rates above are Zipf synthetic; will be replaced with real Qwen4-35B-A3B router trace replays once DS4 trace capture finishes.*

**Major Real-iPhone Finding (`F_NOCACHE` wins 2× over OS Page Cache!):**
- At `38%` wired cache (`3.2 GB`), **`F_NOCACHE` direct NAND `pread` took `15.17 ms` (`4.0 GB/s`!) vs `29.32 ms` for cached `pread`** (and `166.9 ms` for cold `mmap` faults!). On iOS 27 A20 Pro, bypassing the unified buffer cache (`F_NOCACHE`) avoids VM reclamation/copy stalls and unleashes the full **~4.0 GB/s** NVMe DMA engine!
- **Real Overlapped Sequential NAND + Metal Prefill (`100 MiB` Staging RAM, `F_NOCACHE`):**
  - `T=128 (M=4)`: **`2,103 ms` (`3.99 GB/s`) → `60.9 tok/s`**
  - `T=256 (M=8)`: **`2,151 ms` (`3.90 GB/s`) → `119.0 tok/s`**
  - **`T=512 (M=16)`: `2,241 ms` (`3.74 GB/s`) → `228.4 tok/s`** (GPU compute completely hidden behind 4.0 GB/s NAND!)

---

## 5.6 Real Qwen4-35B-A3B Router Trace Simulation & Colab Go/No-Go (Measured via `ds4` on M6)

Captured **3 × 255-token real `Qwen4-35B-A3B` routing traces** (`765` decode tokens total across C11 systems code, B+tree/LSM technical prose, and MoE cache math/reasoning, including 2 full topic switches) from live `ds4` runs on `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` (`DS4_QWEN4_ROUTER_TRACE`), then replayed across exact per-layer sizes ([analyze_qwen4_trace.py](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/analyze_qwen4_trace.py), [trace_sim_summary.json](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/ds4_m6/trace_sim_summary.json)).

### Key Real-Trace Discoveries
1. **Qwen4-35B-A3B routing locality is MUCH stronger than synthetic Zipf (`90%–92.4%` at `3.2 GB`!):**
   - Live `ds4` (`3,128` cached experts = `30.5%` of `10,240`) measured **`86.3%` (code)**, **`88.1%` (prose)**, and **`87.4%` (thinking)** real hit rates, with **`43%–51%` of layers suffering ZERO SSD misses**.
   - Layer-band uniqueness across 255 decode tokens: early `L00–05` = `162–170`, **middle `L06–31` = `130–148` (high locality!)**, late `L32–39` = `145–170`. Global **2-queue SLRU** automatically steals slots from low-entropy middle layers and beats per-layer LRU by **+1.4% to +1.8%** across every budget.
2. **Exact `ISTA GSQ-RCO 2.75 bpw` routed size is ONLY `10.08 GB` (not `13.4 GB`):**
   - Parsed directly from [ista_iq2s_2.75bpw_allocation.txt](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/ista_iq2s_2.75bpw_allocation.txt): the `13.39 GB` GGUF includes `~1.45 GB` protected dense + `~1.0 GB` BF16 `token_embd` + `~0.85 GB` MTP; its 40-layer routed experts are **`10.08 GB`** (`avg 961.2 KiB/E`, `664 KiB` in `L01` → `1,320 KiB` in `L32–39`).
3. **Real consecutive `T=4` MTP expert deduplication is `20.19 / 32` (`63.1%` → `1.58×` dedup):**
   - Better than our earlier `24/32` estimate! Note the **MTP crossover**: at `2.0 GB` wired bank, `T=4` MTP loses to `T=1` on `ISTA 2.75b` because unique misses grow faster than `3.07×` acceptance pays back; at **`3.0–3.2 GB` wired bank**, hit rate crosses `~90%` and Dec 7 MTP flips into a **`+10% to +32%` win** (`67–87 tok/s` overlapped on `iPhone-A20-Pro`).

### Trace-Calibrated `iPhone-A20-Pro` (`iPhone19,4`, A20 Pro, `4.0 GB/s` `F_NOCACHE` NAND) Frontier
*(3-bit dense `8.23 ms` + measured GDN `1.51 ms` + QSA `1.25 ms` + Metal MoE `68.5 GB/s`; `cons` = zero dense/NAND overlap, `ovl` = CoreAI ANE dense overlapped with NAND/NEON misses; MTP4 uses Dec 7 mean `3.07` accepted tokens/step)*

| Routed Format | Routed Size | Wired Bank | SLRU Hit % (OPT %) | Miss MB / tok | `iPhone-A20-Pro` `T=1` (`cons / ovl`) | `iPhone-A20-Pro` MTP4 (`cons / ovl`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Forge `2x16` (`2.08b`)** | **`8.39 GB`** | `2.5 GB` | `88.4%` (`92.9%`) | `30.3 MB` | `51.5 / 64.5 tok/s` | `52.9 / 70.8 tok/s` |
| **Forge `2x16` (`2.08b`)** | **`8.39 GB`** | **`3.2 GB`** | **`92.4%`** (`94.7%`) | **`20.0 MB`** | **`59.3 / 65.5 tok/s`** | **`64.4 / 86.6 tok/s`** |
| **Forge Mixed-VQ (`2.44b`)** | `9.93 GB` | **`3.2 GB`** | `89.7%` (`93.5%`) | `31.9 MB` | `50.1 / 61.5 tok/s` | `51.3 / 68.2 tok/s` |
| **Unsloth `UD-IQ2_XXS`** | `9.46 GB` | **`3.2 GB`** | `90.5%` (`93.9%`) | `28.1 MB` | `52.6 / 62.7 tok/s` | `55.0 / 74.8 tok/s` |
| **ISTA `GSQ-RCO 2.75b` (exact)** | **`10.08 GB`** | `2.5 GB` | `85.3%` (`91.1%`) | `46.0 MB` | `42.6 / 60.1 tok/s` | `40.8 / 50.8 tok/s` |
| **ISTA `GSQ-RCO 2.75b` (exact)** | **`10.08 GB`** | **`3.2 GB`** | **`89.6%`** (`93.4%`) | **`32.6 MB`** | **`49.6 / 61.2 tok/s`** | **`50.7 / 67.2 tok/s`** |
| **Unsloth `UD-IQ2_S`** | `11.19 GB` | **`3.2 GB`** | `87.7%` (`92.5%`) | `42.9 MB` | `43.8 / 58.5 tok/s` | `42.8 / 54.0 tok/s` |
| **DS4 `Q4_K` Routed (`4.50b`)** | `18.12 GB` | **`3.2 GB`** | `77.8%` (`87.1%`) | `125.9 MB` | `22.7 / 27.4 tok/s` | `19.2 / 21.2 tok/s` |

### Data-Driven Colab Go/No-Go Decision
- **NO Colab quantization yet:** `ISTA GSQ-RCO 2.75 bpw` (`10.08 GB` routed, `13.39 GB` total backbone) is ALREADY published, Hessian-calibrated, protects all sensitive control tensors (`ssm_alpha/beta`, `ple_*`, `hc_*`), and hits **`89.6%` (`32.6 MB/tok`) → `~50–61 tok/s` (`T=1`) / `~51–67 tok/s` (MTP4)** at our safe `3.2 GB` wired bank on `iPhone-A20-Pro`.
- **Stage 1 (Zero Colab):** Bring up **`ISTA GSQ-RCO 2.75 bpw`** (or `Unsloth UD-IQ2_XXS` which already has native `ds4` `IQ2_XXS` Metal kernels!) + `IQ4_NL` / `2x16` compressed PLE sidecar on M6 and `iPhone-A20-Pro` as our real end-to-end baseline.
- **Stage 2 (Colab Challenger — ONLY after Stage 1 quality/speed bar is measured):** Train Forge `2x16` (`8.39 GB` routed) from BF16 with protected control tensors if we want the extra **+20% speed (`59–66` `T=1`, `64–87` MTP4)**, `-1.7 GB` NAND, and single unified `vqtbl2q_u8`/Metal LUT kernel vs 7 mixed GGML `IQ1/IQ2/IQ3` dequant kernels.

### Live M6 `ds4 --mtp` Validation (Dec 5 Built-in 1-Draft MTP, External USB-C `SSD4TB`)
- Prompt: B+tree / NVMe (`69` input tokens, `128` generated, `--nothink --mtp --temp 0 --ssd-streaming-cache-experts 6GB`):
  - **Acceptance:** **`66` verify cycles, `51` first drafts accepted (`77.3%` → `1.77` tok/step)**, matching Dec 5 single-draft behavior ([timing_mtp_prose128.log](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/ds4_m6/timing_mtp_prose128.log)).
  - **Cache & SSD crossover confirmation:** `85.1%` hit rate (`3,128` slots = `30.5%`), `17.46 GiB` `pread` at `~226 MB/s` external USB-C (`3.05 t/s` vs `3.29 t/s` non-MTP on the same slow USB-C drive). Directly validates our simulator: **MTP needs `>= ~90%` cache hit rate + fast internal NVMe (`~4.0 GB/s`) + 3-draft Dec 7 MTP (`3.07` accepted/step)** to flip into a large net win.

---

## 5.7 Real PLE / Engram Compression Frontier (`per_layer_token_embd.weight`, `128 × 160M` BF16)

Measured directly on **3,000 held-out real BF16 rows** (8,000 train rows) from `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` ([bench_ple_vq2x16.py](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/bench_ple_vq2x16.py)) using Unsloth's exact relative RMSE metric (`row_RMS_error / row_RMS_signal`, median over 3,000 rows):

| Format | Total Size | bpw | Median Rel RMSE | p95 Rel RMSE | Median Cosine | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Unsloth `Q8_0` *(ref)* | `21.76 GB` | `8.50b` | `0.0053` | — | `~0.99999` | Published reference |
| Unsloth `Q5_1` *(ref)* | `15.36 GB` | `6.00b` | `0.0377` | — | `~0.9993` | Published reference |
| Unsloth `IQ4_NL` *(ref)* | **`11.52 GB`** | `4.50b` | **`0.0758`** | — | `~0.997` | Current GGUF floor |
| **`VQ 2x256` + row FP16 scale** | `10.56 GB` | `4.12b` | `0.0875` | `0.0992` | **`0.99622`** | Byte-indexed (zero bit-unpack), `-1 GB` vs `IQ4_NL` |
| **`VQ 2x64` + row FP16 scale** | **`8.00 GB`** | `3.12b` | **`0.1701`** | `0.1950` | **`0.98556`** | Matches 3-bit scalar (`10.24 GB`) at `-2.24 GB` |
| **`VQ 4x256` + row FP16 scale** | **`5.44 GB`** | **`2.12b`** | **`0.3103`** | `0.3383` | **`0.95101`** | **Best ultra-compact:** beats `VQ 2x16` (`0.3290`) & Scalar 2-bit (`0.3913` @ `7.68 GB`); `34 B/row`, zero bit-unpack! |
| `VQ 2x16` + row FP16 scale | `5.44 GB` | `2.12b` | `0.3290` | `0.3642` | `0.94466` | Dominated by `VQ 4x256` at identical size |
| Scalar Asym 2-bit (`32`-elem) | `7.68 GB` | `3.00b` | `0.3913` | `0.4380` | `0.93343` | Worse quality AND `2.24 GB` larger than `VQ 4x256` |

- **Total iPhone On-Device Storage Budget (`ISTA 2.75 bpw` `13.39 GB` + PLE):**
  - Ultra-compact (`VQ 4x256` PLE): **`18.83 GB` total**
  - Balanced (`VQ 2x64` PLE, `0.986` cos): **`21.39 GB` total**
  - Lossless-tier (`IQ4_NL` PLE, `0.997` cos): **`24.91 GB` total**

---

## 5.8 Real M6 CoreAI ANE Dense Linear Projection Benchmark (`T=1`, `T=4` MTP, `T=64` Prefill)

Built & measured a **4-layer Qwen4 dense linear-projection block** (`3 GDN + 1 QSA = 175.37M` params; `×10 = 1.754B` linear trunk params — **excludes** GDN recurrence, QSA Block-4 indexer/KV gather, norms, `token_embd`, and `lm_head` `508.6M`; see [PROVENANCE_AND_AUDIT.md](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/PROVENANCE_AND_AUDIT.md) for full scope & placement audit!) via [bench_qwen4_coreai_ane.py](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/bench_qwen4_coreai_ane.py) with `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`, 3 shared-weight entry points (`t1`, `t4`, `t64`), and immediate `coreai-cache` purge (3 `aned` dirs logged in [COREAI_CLEANUP_LOG.md](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/COREAI_CLEANUP_LOG.md); nested `.mpsgraphpackage` full-ANE placement remains to be verified explicitly):

| CoreAI ANE Format | 4L `.aimodel` (40L Trunk) | Extra Wired (`t4` + `t64`) | `T=1` (`4L` → `40L`) | **`T=4` MTP (`4L` → `40L`)** | **`T=64` Prefill (`4L` → `40L`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`LUT4` (`uint4`, `cd=1`)** | `87.7 MB` (`877 MB`) | **`+0.00 GB`** | `0.89 ms` → **`8.92 ms`** (`112 t/s`, `98.3 GB/s`) | **`0.90 ms` → `8.98 ms`** (`445 t/s` dense!) | **`0.99 ms` → `9.95 ms`** (`6,434 t/s` dense!) |
| **`VQ 2x16` (`uint4`, `cd=2`)** | `43.9 MB` (`439 MB`) | **`+0.00 GB`** | `0.69 ms` → **`6.91 ms`** (`145 t/s`) | **`0.74 ms` → `7.39 ms`** (`541 t/s` dense!) | **`1.04 ms` → `10.36 ms`** (`6,180 t/s` dense!) |

*(Hardware note discovered during compile: CoreAI `pack_uintx` supports **`uint2 | uint4 | uint6`** only — not scalar `uint3`, so 3-bit ANE density uses **`2x64` (`uint6, cluster_dim=2`)**.)*

### Crucial Architectural Breakthrough for `iPhone-A20-Pro` (`iPhone19,4`) Dual-ANE MTP `T=4`
- On Metal GPU (`iPhone-A20-Pro`), scaling dense from `T=1 → T=4` **more than doubled** latency (`10.98 ms → 24.83 ms`, `2.26×`).
- On **CoreAI ANE**, scaling dense from **`T=1 → T=4` costs literally `+0.06 ms` (`+0.7%`, `8.92 → 8.98 ms` for 40L `LUT4`)**, and `T=64` prefill is **`9.95 ms` (`6,434 tok/s`)** — with **ZERO extra wired memory** for the extra entry points!
- Combining CoreAI ANE dense (`~9–11 ms` for `T=4` on A20 Pro) + disjoint Metal GPU `3.2 GB` hot-expert bank + `F_NOCACHE` `4.0 GB/s` NAND + NEON cold misses + Dec 7 3-draft MTP (`3.07` accepted/step):
  - **`ISTA GSQ-RCO 2.75 bpw` (`10.08 GB` routed, `89.6%` SLRU):** projected **`~70–85 tok/s`** on `iPhone-A20-Pro`!
  - **`Forge 2x16` (`8.39 GB` routed, `92.4%` SLRU):** projected **`~95–115 tok/s`** on `iPhone-A20-Pro`!

---

## 5.9 Live End-to-End M6 Benchmark: `ISTA GSQ-RCO 2.75 bpw` + `IQ4_NL` Engram + Dec 7 MTP (`llama.cpp`)

Built upstream `llama.cpp` (`b1-4a31d3e`, Metal + M6 SME) on `/Volumes/SSD4TB/src/llama.cpp/build/` and ran `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (`13.39 GB`, resident on M6 Metal alongside live `v8_server`) + `--ple Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (`11.52 GB`, demand-paged via `-ot per_layer_token_embd=CPU`) on the exact C11 SPSC ring buffer prompt (`256` tokens, `--reasoning off --temp 0`):

| Config | Prefill | Decode (`tg`) | Speedup | Mean Committed Tok/Cycle | Acc / Pos (`d1 / d2 / d3`) | Draft Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T=1` Baseline (no MTP)** | `249.4 t/s` (`310.9` prose) | **`50.77 t/s`** (`19.70 ms/tok`) | `1.00×` | `1.00` | — | `0 ms` |
| **Built-in ISTA MTP (`n_max=2`)** | `236.9 t/s` | **`68.93 t/s`** (`14.51 ms/tok`) | `+35.8%` | `2.58` *(max 3)* | `0.859 / 0.717` | `722 ms` |
| **Separate Dec 7 `-md Q4_K` (`n_max=2`)** | `223.8 t/s` | `66.81 t/s` (`14.97 ms/tok`) | `+31.6%` | `2.58` *(max 3)* | `0.859 / 0.717` | `981 ms` |
| **Separate Dec 7 `-md Q4_K` (`n_max=3`, code)** | `226.8 t/s` | `69.16 t/s` (`14.46 ms/tok`) | `+36.2%` | **`3.19`** *(max 4)* | `0.838 / 0.725 / 0.625` | `1,170 ms` |
| **Separate Dec 7 `-md Q4_K` (`n_max=3`, prose)** | `285.9 t/s` | `60.90 t/s` (`16.42 ms/tok`) | `+19.4%` | **`2.87`** *(max 4)* | `0.798 / 0.652 / 0.416` | — |
| **Built-in ISTA MTP (`n_max=3`, code)** | `223.6 t/s` | **`73.98 t/s`** (`13.52 ms/tok`) | **`+45.7%`** | **`3.15`** *(max 4)* | **`0.827 / 0.716 / 0.605`** | **`867 ms`** |

- **Key Takeaways:**
  1. `ISTA GSQ-RCO 2.75 bpw` includes the Dec 7 updated MTP weights (identical `0.859 / 0.717` at `n_max=2` and close `3.15` vs `3.19` mean committed tokens/cycle at `n_max=3` reflecting ISTA mixed vs `Q4_K` MTP quantization, while running faster and using `0 MB` extra RAM vs `-md Q4_K`).
  2. **`74.0 tok/s`** end-to-end on a base Apple M6 (`153.6 GB/s` DRAM) with sharp, clean C11 code and technical prose at **`2.75 bpw`** confirms zero need to rush Colab quantization before building the `iPhone-A20-Pro` iPhone sidecar runtime.

---

## 5.10 Live Integrated Physical iPhone (`iPhone-A20-Pro`, `iPhone19,4`) End-to-End Verification (`ISTA 2.75 bpw` + `IQ4_NL` PLE)

Running the **real, complete `23.19 GiB` Qwen4-35B-A3B model** live on physical `iPhone-A20-Pro` (`iOS 27.3`, A20 Pro, no draft, zero CoreAI) via `Qwen4PhoneVerify` (`llama.cpp` `4a31d3eb`, full details in [PROVENANCE_AND_AUDIT.md](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/PROVENANCE_AND_AUDIT.md#L76-L108)):
- **Exact Parity vs M6:** **5/5 bit-identical top-5 prefill logits to 4 decimals** (`25.9681` CPU MoE; `25.9772` GPU MoE cache) and **48/48 identical greedy token IDs** across cold, reset, and warm passes.
- **Controlled `F_NOCACHE` vs `mmap` A/B (`2,600 MiB` GPU MoE cache, `86.97%` hit rate, `3.09 GB` peak footprint, `3.58 GB` still free):**
  - `F_NOCACHE` (`c2`): **`26.06 / 29.68 t/s`** prefill, **`14.10 / 19.03 t/s`** decode (`med 51.5 ms/tok`, `nominal`)
  - `mmap` (`c3`): `7.33 / 10.83 t/s` prefill, `5.76 / 10.64 t/s` decode (`med 80.5 ms/tok`, `nominal`)
  - **iOS `F_NOCACHE` wins `3.55×` cold prefill, `2.45×` cold decode, `1.79×` warm decode!**
- **Sustained `128`-token decode (`3,200 MiB` cache, `F_NOCACHE`, `ctx=2048`, `c4`):** Peak `phys_footprint = 3,710.1 MB` (`2.92 GiB` free), **`91.25%` real hit rate**, **`33.75 t/s` prefill**, **`13.92 / 19.03 t/s` decode (`med 50.4 ms/tok`)**, `nominal → fair` thermals (and `c5` at `4,200 MiB` hit **`93.76%`** hit rate inside `4,702 MB` peak while revealing `fair` thermal throttling down to `13.33 t/s`).
- **Built-in Dec 7 MTP on Physical `iPhone-A20-Pro` (`F_NOCACHE`, `blk.40` resident on GPU, `cpu_share=0.0`):**
  - Prose `mtp=3`, `cache=2800` (`m2`): **`16.02 / 27.19 t/s`** (`+42.9%` over `19.03 t/s`!), `mean_committed = 2.76 tok/cycle`, peak `3,272 MB` (`3.38 GB` free), `nominal`, **48/48 bit-identical vs M6**.
  - Prose `mtp=3`, `cache=3500`, `n=128` (`o5`): **`21.52 / 27.91 t/s`**, **`90.32%` MoE cache hit rate**, peak `3,995 MB` (`2.66 GB` free), 128/128 parity.
  - C11 Code `mtp=3`, `cache=2800`, `n=128` (`m3`): **`23.48 t/s` COLD / `27.62 t/s` WARM**, **`mean_committed = 3.34 tok/cycle` (`80.2%`, `0.868/0.789/0.684`)**, peak `3,303 MB`, stayed **`nominal`** through all 256 tokens!
  - C11 Code `mtp=3`, **`cache=3500`**, `n=128` (`o3`): **`23.29 t/s` COLD / `30.43 t/s` WARM** (**broke `30 tok/s` on physical iPhone** even at `thermal=fair`!), peak `4,000 MB` (`2.66 GB` free), 128/128 parity. *(Setting `cpu_share=0.4` in `o4` regressed `-35%` to `19.68 t/s` — always keep `cpu_share=0.0` on iPhone!)*
- **Long-Context QSA Prefill Optimization & Needle Retrieval (`4K` & `8K` on Physical `iPhone-A20-Pro`):**
  - `4K` (`3,926` tok, `c=6144`): `ubatch=128` (`m4`) `52.57 t/s` (`155 GiB` I/O, `fair`) → `ubatch=512` (`o1`) **`149.53 t/s`** (`53.7 GiB` I/O, **`nominal`**) → **`ubatch=2048` (`o6`) `269.90 t/s` (`14.55s`, `5.13×` faster, `18.69 GiB` I/O = `8.3×` less flash read, peak `2,946 MB` with `3.72 GB` free!)**, 5/5 bit-identical logits + 48/48 M6 parity, **100% exact verbatim `ANEMLL-QWEN4-7492-OMEGA`**! *(`ubatch=4096` in `o7` hit Jetsam `signal 9` during `sched_reserve` due to `~4.16 GiB` Metal compute buffer — motivating a custom layer-by-layer prefill scratch buffer `< 64 MiB` to reach `500–800+ t/s`.)*
  - `8K` (`8,108` tok, `c=10240`): `ubatch=128` (`m5`) `53.78 t/s` (`306 GiB` I/O) → `ubatch=512` (`o2`) **`152.06 t/s`** (`103 GiB` I/O, `fair`) → **`ubatch=2048` (`o8`) `199.86 t/s` (`40.6s`, `3.72×` faster, `35.13 GiB` I/O = `8.7×` less flash read, peak `3,050 MB` with `3.62 GB` free!)**, 5/5 bit-identical logits + 96/96 M6 parity, **100% exact verbatim `ANEMLL-QWEN4-7492-OMEGA` between Log Entry 043 and 044**!
- **Real End-to-End PLE Precision Sweep & Generation/Needle Quality (`M6`, `ISTA 2.75 bpw`, `cb_eval` on `ple_embd`):**
  - Perplexity (`535` tok): `IQ4_NL (11.52 GB)`: `PPL 3.220` | **`VQ 2x64 (8.00 GB)`**: `PPL 3.195` (`-0.76%`, `KL 0.0136`, `Top-1 95.3%`) | **`VQ 4x256 (5.44 GB)`**: **`PPL 3.229` (`+0.30%`, `KL 0.0190`, `Top-1 94.9%`)** | `Zero-PLE`: `PPL 31.928` (`+891.7%`).
  - Generation & Needle ([m6_ple_eval_ext.mm](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/m6_ple_eval_ext.mm)): **`VQ 4x256` (`5.44 GB`) achieved `128/128` bit-exact C11 SPSC code tokens vs `IQ4_NL`, 5/5 factual Engram answers intact, and exact verbatim 4K needle retrieval (`ANEMLL-QWEN4-7492-OMEGA`)** (`Zero-PLE` collapsed on all 3). Confirms **`18.83 GB` total iPhone package** (`ISTA 2.75b + VQ 4x256 PLE`) is production-viable!
- **Full-Op Qwen4 GDN CoreAI ANE Audit (`M6`, [bench_qwen4_coreai_fullop.py](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/bench_qwen4_coreai_fullop.py)):**
  - Verified **`PLACEMENT STATUS: fully_ane`** (`mps.fullyPlacedOnANE` + `mps.noGPUActivity`, `gpu_regions=0`, `compile_modes=[2]`) on a real full-op GDN layer (RMSNorm + `conv1d` + safe `softplus` + `32×128×128` GDN recurrence + shared expert + mHC): **`T=1`: `0.88 ms/L`**, **`T=4`: `1.03 ms/L`** (`+0.15 ms` for 4× tokens, zero GPU heat!).
- **Live On-Device Physical `iPhone-A20-Pro` (`h19p`, A20 Pro) CoreAI ANE & Dual-ANE Probe ([ane_dual_probe.log](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/alexduo_real/ane_dual_probe.log)):**
  - **Full-op 1L GDN (`22.7 MB` `LUT4`) on A20 Pro ANE:** **`T=1`: `0.60 ms/L`**, **`T=4`: `0.90 ms/L`** (`27.1 ms`/30L = `6.78 ms/tok`), **`T=8`: `1.47 ms/L`** — **faster than M6!**
  - **Real Dual-ANE Hardware Parallelism Verified:** Running 2 independent `GDN t8` models concurrently scaled **`1.75×`** (`1.68 ms` wall vs `1.47 ms` single = `0.84 ms/call`!) — compute-bound GDN graphs genuinely run in parallel on `h19p`'s Dual-ANE pipes (whereas `86.1 MB` 4L dense chunks saturate the `85.2 GB/s` LPDDR5X bus at `1.06×–1.09×`!).
  - **4L Dense Chunk (`86.1 MB` `LUT4`) on A20 Pro ANE vs CoreAI GPU:** **`t1` `1.09 ms` (`15.3×` faster than GPU)**, **`t4` `1.11 ms` (`13.4×` faster, `359 t/s` dense)**, **`p64` `1.22 ms` (`12.5×` faster, `5,251 t/s` dense prefill!)**, staying **`thermal=nominal`** across all 4 suites! Auto-purged `AIModelCache` & temp files cleanly.
- **Real Direct `BF16 → QVQ4` (`5.440 GB`, `34 B/row`) PLE Sidecar Built & Verified End-to-End ([convert_ple_bf16_to_vq4x256.py](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/convert_ple_bf16_to_vq4x256.py), [m6_ple_sidecar_eval.mm](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/m6_ple_sidecar_eval.mm)):**
  - Converted all `160,003,584` real BF16 PLE rows directly to `/Volumes/SSD4TB/Qwen4-35B-A3B/engram/qwen4_ple_vq4x256_bf16.bin` (`5.440 GB`, `med_cos = 0.9515`), avoiding `IQ4_NL` double-quantization.
  - Live `pread` + ARM64 NEON (`vld1q_f32`/`vmulq_f32`) end-to-end eval in `llama.cpp`: `PPL = 3.230` vs `3.220` (`+0.31%`) on the 535-token passage, while a broader 5-way Pareto + `json.gbnf` 17-token verbatim comment + Dec 7 MTP3 gate ([ple_pareto_mtp_gate.log](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/ista_m6/ple_pareto_mtp_gate.log)) showed `VQ 4x256 LS` drops prose MTP3 acceptance `-24%` (`1.86` vs `2.44 tok/cyc`) and loses verbatim memorization (`50.76` vs `6.11` PPL), whereas **`VQ 2x64 LS` (`8.00 GB`)** preserves MTP3 (`2.40` code / `2.64` prose) and cuts verbatim loss `2.3×` (`21.74` PPL). Live cold `F_NOCACHE` 16-head NAND lookup on physical `iPhone-A20-Pro` ([ple_fnocache_io_bench.log](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/alexduo_real/ple_fnocache_io_bench.log)) takes only **`0.293–0.343 ms/tok`** across all formats → **keep `IQ4_NL` (`11.52 GB`) as primary quality reference and `VQ 2x64 LS` (`8.00 GB`) as compact tier**.
- **Live Single-Pass 4K/8K MoE Prefill Pipeline on Physical `iPhone-A20-Pro` ([singlepass_4k8k_prefill.log](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/alexduo_real/singlepass_4k8k_prefill.log)):**
  - Pipelining 8-thread `F_NOCACHE` `pread` (`11.07 GB` cold / `8.30 GB` warm) with real Metal 4 `simdgroup_matrix` LUT4 MoE GEMMs inside a bounded `< 64 MiB` staging ring (`91.5 MB` peak app footprint, `6.56 GB` free, **`thermal=nominal`**!) achieved **`732.3 t/s` MoE (`642.6 t/s` combined with measured A20 Pro ANE `p64` dense!) at 4K cold** and **`708.5 t/s` MoE (`624.3 t/s` combined) at 8K warm** — exceeding Galaxy Z Fold 8 NPU (`~520 t/s` reading, `~22 t/s` writing in `6 GB`) on both reading and writing (`30.43 t/s` decode)!
- **Real-Weight `blk.0` Full-Op GDN + mHC Parity & `h19p` ANE Rule ([export_real_blk0_ane.py](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/export_real_blk0_ane.py), [real_blk0_ane_parity_v2.log](file:///Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/alexduo_real/real_blk0_ane_parity_v2.log)):**
  - Verified exact real-weight `blk.0` PyTorch FP32 (`cos = 1.000000`) and FP16 (`cos = 0.999999`, `max_abs = 0.00091`) parity vs `llama.cpp` BF16 after fixing tiled GQA broadcast and FP16-safe `(sqrt(eps)/mx)^2` norm. On physical `iPhone-A20-Pro` (`h19p`), `8192`-channel mHC + batch-4 reshape triggered `ANECCompile` fallback on `LUT4` (`4.50 ms/L`), proving the optimal hybrid split is **mHC stream mixing on Metal (`~0.04 ms/L`) + pure `N=1` GDN/Shared-Expert on CoreAI ANE (`0.60 ms/L` `T=1`, `0.90 ms/L` `T=4`)**.

---

## 6. Reproducing the M6 Benchmarks

```zsh
# 1. Full 8.39 GB MoE + SSD + NEON + Metal suite
clang -O3 -fobjc-arc -framework Foundation -framework Metal \
  research/qwen4/bench_ssd_moe_2x16.m -o /tmp/bench_ssd_moe_2x16
/tmp/bench_ssd_moe_2x16 --file /tmp/qwen4_moe_2x16_full.bin --experts 10240 --steps 25

# 2. QSA Sparse Attention (8K-256K) + GDN + Full 2.284B Dense Backbone suite
clang -O3 -fobjc-arc -framework Foundation -framework Metal \
  research/qwen4/bench_qwen4_dense_qsa.m -o /tmp/bench_qwen4_dense_qsa
/tmp/bench_qwen4_dense_qsa
```

