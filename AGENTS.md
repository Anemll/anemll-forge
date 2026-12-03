# AGENTS.md - Bonsai 2.5 Deployment & Operations (`bonsai-2.5` branch)

This file documents verified deployment, testing, and maintenance workflows for **Ternary-Bonsai-2.5-27B** on the Apple M6 Neural Engine (Core AI) in the `bonsai-2.5` branch of `Anemll/anemll-forge`.

Created using Bonsai by **Prism ML** (`prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit`, Copyright 2026-present Prism ML, Inc., Apache-2.0, built from `Qwen/Qwen3.8-27B`, Copyright 2026 Alibaba Cloud, Apache-2.0).

## 1. Branch & Published Hugging Face Bundles

- **GitHub branch:** `bonsai-2.5` (`git clone -b bonsai-2.5 https://github.com/Anemll/anemll-forge.git`)
- **64K Pure-ANE bundle (M6 16 GB+):** `anemll/anemll-forge-bonsai-2.5-27B-64K` (`9.83 GiB`, 52 files)
  - Context ladder: `8K, 16K, 32K, 48K, 64K` (`kv8` segments `[8K, 8K, 16K, 16K, 16K]`) + rung-sliced decode entries `24K/40K/56K` (`42` functions/chunk).
  - Supports `forge.py compile --ctx 32K`, `--ctx 48K`, or full `64K` directly from the downloaded HF bundle (no internal checkpoints required). `--ctx 48K` is live-verified on M6 (`3m31s` compile, `70.9 tok/s` 8K coding decode, `234 tok/s` cold prefill, `2/2` dual-needle PASS at 42K, `+12.43 GiB` RAM delta).
- **96K Pure-ANE bundle (M6 24 GB / 32 GB+):** `anemll/anemll-forge-bonsai-2.5-27B-96K` (`9.83 GiB`, 55 files)
  - Context ladder: `8K, 16K, 32K, 64K, 96K` (`kv8` segments `[8K, 8K, 16K, 32K, 32K]`) + rung-sliced decode entries `24K/40K/48K/56K`.
- **Weights & drafter:**
  - Target: `G4-8` `2x16` VQ + `400` rank-32 LoRA + 8K-96K long-context QAT (`2.15 bpw` over the 24.35B 64-layer body: `6.08 GiB` raw / `6.23 GiB` Core AI chunks; `head_T8.aimodel` `0.30 GiB`, `mmap` FP16 embeddings `2.37 GiB`, and 3-bit drafter `0.91 GiB` outside).
  - Drafter: `G4-9` body-only DFlash2 (`m6_all3_gptq`, 3-bit `2x64` VQ, `685 MiB`, `MASK_SCALE=1.0`, sharing `head_T8.aimodel`).

## 2. Single-Mac Pure-ANE Deployment (Apple M6, 0 B GPU)

### First-Time Setup

```zsh
git clone -b bonsai-2.5 https://github.com/Anemll/anemll-forge.git
cd anemll-forge
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-inference.txt
bash coreai/swift_bridge/build.sh

# Download and SHA-256 verify the 64K (or 96K) bundle
python forge.py download --repo anemll/anemll-forge-bonsai-2.5-27B-64K --output ~/Models/bonsai25-64k
```

### One-Time ANE Compile (Choose Context Cap for Your RAM)

Core AI compiles each chunk as a whole and reserves ANE scratch for its largest compiled function. Passing `--ctx` derives a capped copy under `~/.anemll-forge/builds/` (using `scripts/ctx_variant.py`) with shorter compile time and lower ANE wired memory:

- **M6 16 GB (recommended starting point - `32K`):**
  ```zsh
  python forge.py compile --build ~/Models/bonsai25-64k/coreai --ctx 32K
  ```
- **M6 16 GB (`48K` - verified `+12.43 GiB` RAM delta, `3m31s` compile):**
  ```zsh
  python forge.py compile --build ~/Models/bonsai25-64k/coreai --ctx 48K
  ```
- **M6 24 GB / 32 GB+ (or 16 GB stress testing - full `64K`):**
  ```zsh
  python forge.py compile --build ~/Models/bonsai25-64k/coreai
  ```
- **M6 24 GB / 32 GB+ (`96K` bundle):**
  ```zsh
  python forge.py compile --build ~/Models/bonsai25-96k/coreai
  ```

### Verify & Serve

```zsh
# Verify SHA-256 inventory and run a speculative smoke test
python forge.py quick-test --bundle ~/Models/bonsai25-64k

# Serve OpenAI-compatible API (Pure ANE, 0 B GPU)
# IMPORTANT: When using a --ctx 32K or --ctx 48K capped compile, pass matching CTX so the server loads the capped build!
BUNDLE=~/Models/bonsai25-64k CTX=32768 PORT=8766 scripts/bonsai25_ane_serve.sh   # 32K cap
BUNDLE=~/Models/bonsai25-64k CTX=49152 PORT=8766 scripts/bonsai25_ane_serve.sh   # 48K cap
BUNDLE=~/Models/bonsai25-64k CTX=65536 PORT=8766 scripts/bonsai25_ane_serve.sh   # full 64K
```

## 3. Critical Operational Rules & Gotchas

1. **Always run the server at `NI=0` (never `zsh` default background `NI=+5`):**
   - In `zsh`, backgrounding with `nohup ... &` without `setopt NO_BG_NICE` assigns `NI=+5`, which throttles ANE scheduling and slows draft/verify latency 4-5x (`20 -> 112 ms` draft, `92 -> 355 ms` verify).
   - Always launch with `setopt NO_BG_NICE` or Python `subprocess.Popen`, and confirm `ps -o ni= -p <pid>` reports `0`.
2. **Core AI bonded compile mode:** Always keep `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` on M6 (`macOS 27+`). `scripts/bonsai25_ane_serve.sh` sets this automatically.
3. **Cache key:** Core AI ANE compile cache is keyed by macOS build + Python executable name (`python` vs `python3`). Use the same Python binary for `forge.py compile` and serving.
4. **Memory architecture:**
   - `model/embed_tokens_fp16.npy` (`2.37 GiB`) is loaded via `np.load(mmap_mode="r")` (or row-read `NpyRows` on external volumes), so only active token rows page into RAM and clean pages drop under pressure without swapping.
   - `kv8` cache costs `32.25 KiB/token` (`0.25 GiB` @ 8K, `1.01 GiB` @ 32K, `1.51 GiB` @ 48K, `2.02 GiB` @ 64K, `3.02 GiB` @ 96K).
   - Reference Pure-ANE totals measured on a 32 GB M6 Mac mini with the 3-bit G4-9 drafter: `~11.9 GiB` (8K), `~13.4 GiB` est. (32K), `+12.43 GiB` delta (48K live at 42K), `+12.45 GiB` delta / `~15.3 GiB` peak (64K), `~19.9 GiB` (96K).
5. **Sampling defaults (official Prism ML Bonsai 2.5):**
   - Thinking (`xhigh` default): `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`.
   - Non-thinking / instruct: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`.
6. **Drafter & attention flags:** `ATT_INT8MM=""` (FP16 attention matmul for G4-8), `NGRAM_DRAFT=0`, `MASK_SCALE=1.0`, `DRAFT_RING_SNAP=fix`.

## 4. Two-Mac TP2 Deployment (`2x ANE + 2x GPU` over TB4 RDMA)

- **Code:** `research/v8_prefill/pipe/tp2/{export_tp2_64l.py,export_tp2_drafter.py,tp2_worker.m}`
- **Key settings for Bonsai 2.5 G4-8:**
  - Explicit Hadamard signs (`rotation_signs.safetensors`), `VQ2x16` target + `2x GPU` `G4-9` drafter (`m6_all3_gptq`, balanced `8704/8704`, `mask_scale.f32=1.0`).
  - `T=16 dyn_t8=1`, `pure_gpu_ffn=1` (`8K`+`9K` GPU decode FFN with full ANE `pf64_8` prefill), `TP2_DENSE_1P=1`, `TP2_R20=1`.
  - Bit-exact `2.31 ms` Even/Odd scalar `1x16` LUT4 head (`head_tp{0,1}_half.eo`).
  - **RDMA `MSG` size:** Always pass base `MSG=81920` even with `--T 16` (`RDMA_EXCH16` automatically doubles to `163840`).
- **Verified performance (96K):** Up to `139.4 tok/s` decode (HumanEval 1 at 8K; `117.5 tok/s` at 96K), `1,346 -> 854 tok/s` cold prefill (8K-96K), `~7.5 / ~6.4 GiB` per Mac at 96K (fits two 16 GB M6 Macs).

## 5. Internal Re-Export, Release Staging & Compliance

- **Internal re-export (requires non-published G4-8 weights on SSD4TB):**
  - `scripts/bonsai25_v8_build.sh` (full V8 build)
  - `scripts/bonsai25_build_48k.sh` (standalone 48K or `--include-64k` 64K-with-native-48K-segment; supports `--dry-run`)
- **HF release staging:** `scripts/stage_bonsai25_release.py` strips unused GPU/DecSplit entries to Pure-ANE, writes portable manifests, generates SHA-256 `release.json`, and verifies via `hf_release.verify`.
- **Apache-2.0 Section 4 compliance (mandatory for any HF update):**
  - Preserve upstream Apache-2.0 `LICENSE` and `drafter/LICENSE`.
  - Keep the **verbatim** upstream Prism ML `NOTICE.txt` inside `NOTICE` (`Copyright 2026-present Prism ML, Inc.`, `"Created using Bonsai by Prism ML."`, `Qwen3.8-27B`, `Copyright 2026 Alibaba Cloud`).
  - Document all conversion/quantization changes in `MODIFICATIONS.md`.
- **Unit tests:**
  ```zsh
  python -m unittest discover -s tests -p "test_bonsai_*.py" -v
  ```
- **Do not claim iPhone inference works** on Bonsai 2.5 27B; target hardware is Apple M6 macOS 27+.
