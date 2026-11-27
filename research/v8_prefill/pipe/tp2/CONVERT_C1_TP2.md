# Agent Runbook: Convert Qwen3.8-27B Forge C1 + Job B (GPTQ) / Job D (QAT) Drafter for Latest Best TP2 (`100.8 tok/s` Decode + `1,112 tok/s` Cold 32K Prefill)

This runbook gives an agent the exact end-to-end procedure to convert:
- **Target model:** Qwen3.8-27B Forge **C1** (fused LoRA export: 80 shards, 256 FP16 `*.lr_a`/`*.lr_b` pairs; full-attention rank `64`, MLP rank `32`)
- **Primary drafter:** **Job B LUT4 GPTQ** (no-head Core AI package for `TP2_ONLY` + 2-ANE `TP2_OP_DRAFT_HEAD`)
- **Optional comparison drafter:** **Job D LUT4 QAT** (separate output directory)

Target runtime: **Arch 3A 64L `TP2_ONLY`** (`RDMA-tp2` commit `e558d90`, archived in `/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/archive_100tps_1100pf/`).

## Prerequisites & Hard Rules

1. **Worktree / branch:** `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2` (`RDMA-tp2`, `e558d90` or later). Never `git push`. Never edit `C/tp2srv`, `pipe/dual/`, or `pipe/pp2/`.
2. **Internal disk for Rank 0:** m6 Rank 0 models MUST live on m6 internal disk (`/Users/anemll/tp2deploy/...`), never on `/Volumes/SSD4TB` (exFAT `mmap` risks `SIGBUS`). Check `df -h /` has **`>= 50 GiB` free** on m6 before any cold Core AI ANE compile so `aned` does not evict served HWX programs.
3. **Swap watchdog:** Arm `swap_watchdog.sh <pid> 1024 <log>` on every export/build job on both Macs (m6: `/Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh`, m6b: `~/pp2/tools/swap_watchdog.sh`).
4. **Python environments:**
   - m6: `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python`
   - m6b (`coreai_torch` exports): `~/tp2/coreai_venv/bin/python`
   - Never `pip install` into the shared `.venv`.
5. **Locks & Gate:** Before stopping port `8765` or touching m6b ANE, verify `$S/gate_8765.sh` passes (Pi idle), acquire `8765` and `m6b-ane` locks (`$S/lock.sh`), journal every Core AI load (`jr_m6.py` / `~/pp2/tools/jrnl.py`), and restore `C/tp2srv` + smoke `56bff81f2fcd1d89` if running a test window.
6. **Rank compatibility verified:** `export_tp2_64l.py`, `tp2_mix_v2.metal`, and `tp2_worker.m` natively support arbitrary `R_LR` multiples of 32 (`R_LR=32` for C1 MLP, `R_LR=64` for C1 full-attention and base DeltaNet). Dropping MLP rank from `96` to `32` reduces ANE/GPU LR compute and package size automatically.

---

## Step 1: Assemble the C1 Quantized Export Directory (`EXPORT_DIR`)

Base release export (revision `21cd9aaa7ab54efc67acc37b627f7e63d42ca1c4` of `anemll/anemll-quantized-qwen3.8-27b-for-CoreAI`):
- Local copy on m6 SSD: `/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_mixh_s600_k1_mat`
- If not present locally, download `export/release_vq3pA_mixh_s600_k1_mat` at revision `21cd9aaa7ab54efc67acc37b627f7e63d42ca1c4`.

Let:
- `BASE_EXPORT=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_mixh_s600_k1_mat`
- `C1_DIR=<path to downloaded C1 factors and manifest directory>`
- `DST_EXPORT=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1`

Run this assembly script on m6 (preserves original input basis, all `safetensors` metadata, all 3-bit quantized weights, `lm_head.safetensors`, and all release DeltaNet factors; replaces only the 256 matching `*.lr_a` / `*.lr_b` FP16 factor pairs across the 80 C1 shards):

```python
# Save as /tmp/assemble_c1.py and run with:
#   BASE_EXPORT=... C1_DIR=... DST_EXPORT=... /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python /tmp/assemble_c1.py
import json, os, shutil
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

base = Path(os.environ["BASE_EXPORT"])
c1 = Path(os.environ["C1_DIR"])
dst = Path(os.environ["DST_EXPORT"])
dst.mkdir(parents=True, exist_ok=True)

# 1. Load C1 manifest or discover C1 shard files (80 shards, 256 lr_a/lr_b pairs)
c1_shards = {p.name: p for p in sorted(c1.rglob("layer_*.safetensors"))}
assert len(c1_shards) == 80, f"Expected 80 C1 shards, found {len(c1_shards)}"

replaced_pairs = 0
for src_file in sorted(base.iterdir()):
    out_file = dst / src_file.name
    if src_file.name not in c1_shards:
        if out_file.exists() or out_file.is_symlink():
            out_file.unlink()
        if src_file.is_file():
            shutil.copy2(src_file, out_file)
        continue

    t_base = load_file(src_file)
    t_c1 = load_file(c1_shards[src_file.name])
    with safe_open(src_file, framework="pt") as fh:
        meta = fh.metadata() or {}

    is_mixer = src_file.name.endswith("_mixer.safetensors")
    c1_keys = sorted(k for k in t_c1.keys() if k.endswith(".lr_a") or k.endswith(".lr_b"))
    assert len(c1_keys) % 2 == 0 and len(c1_keys) > 0, (src_file.name, c1_keys)
    for k in c1_keys:
        v = t_c1[k].to(torch.float16).contiguous()
        if k.endswith(".lr_a"):
            r = v.shape[1]
            expected_r = 64 if is_mixer else 32
            assert r == expected_r, f"{src_file.name}:{k} rank {r} != {expected_r}"
            replaced_pairs += 1
        else:
            r = v.shape[0]
            expected_r = 64 if is_mixer else 32
            assert r == expected_r, f"{src_file.name}:{k} rank {r} != {expected_r}"
        t_base[k] = v

    save_file(t_base, out_file, metadata=meta)

assert replaced_pairs == 256, f"Expected 256 factor pairs replaced, got {replaced_pairs}"
print(f"OK: assembled C1 export in {dst} ({len(c1_shards)} shards updated, {replaced_pairs} FP16 factor pairs)")
```

Verify no `basis.json` exists in `DST_EXPORT` (original input basis preserved) and that `lm_head.safetensors` is present and unchanged.

Sync `DST_EXPORT` to m6b so both Macs can export their own rank in parallel without cross-copying large `.aimodel` packages:

```zsh
rsync -av --delete /Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1/ 10.1.12.62:~/tp2/src_c1/
```

---

## Step 2: Export the 64L TP2 Model in Parallel on Both Macs (Best `model64_pf2048` Layout)

The latest best TP2 layout (`100.8 tok/s` 2K decode, `90.6 tok/s` 32K decode, `35.4 tok/s` 2K chat, `1,112 tok/s` cold 32K prefill) uses:
- **Entries:** `t8,t16,pf64,pf64_8` (dynamic per-cycle `T=8`/`T=16` decode + `Ffn8_1io` 512-tok/call prefill for `PF4096`)
- **ANE FFN compression:** `--wl3a8 --fast-had --lr-i8 --dec-wl3a8` (100% shared chunk-0 weights between decode and prefill)
- **Rank 0 (m6):** `3K` ANE + `5K` GPU decode / `8K` full-ANE prefill (`--dec-ane0 3072 --pf-ane0 8192 --pf-chunks0 3072,5120`)
- **Rank 1 (m6b):** `4K` ANE + `5K` GPU decode / `9K` full-ANE prefill (`--dec-ane1 4096 --pf-ane1 9216 --pf-chunks1 4096,5120`)
- **Fresh GPU weights:** Do **NOT** pass `--ane-only` and do **NOT** symlink `gpu/` from an older super-adapter! C1 updates both full-attention (`R=64`) and MLP (`R=32`) GPU weights, which `export_tp2_64l.py` exports into `tp{0,1}/gpu/L0..L63` automatically during `--chunk 0..7`.

Copy the latest `export_tp2_64l.py` to m6b if not already synced:

```zsh
scp /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/research/v8_prefill/pipe/tp2/export_tp2_64l.py 10.1.12.62:~/tp2/export_tp2_64l.py
```

### 2a. Rank 0 Export on m6 (internal disk `/Users/anemll/tp2deploy/model64_c1`)

Run with Pi idle and swap watchdog armed (one chunk per fresh subprocess for `<5 GB` peak RAM):

```zsh
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
EXP=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/research/v8_prefill/pipe/tp2/export_tp2_64l.py
OUT=/Users/anemll/tp2deploy/model64_c1
mkdir -p "$OUT/logs"

for c in 0 1 2 3 4 5 6 7; do
  EXPORT_DIR=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1 \
  MODEL=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model \
  MLP_SILU=tanh \
  $PY "$EXP" --out "$OUT" --rank 0 --chunk "$c" \
    --entries t8,t16,pf64,pf64_8 --wl3a8 --fast-had --lr-i8 --dec-wl3a8 \
    --dec-ane0 3072 --pf-ane0 8192 --pf-chunks0 3072,5120 \
    > "$OUT/logs/c${c}.log" 2>&1 &
  JPID=$!
  /Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh "$JPID" 1024 "$OUT/logs/c${c}.wd.log" &
  WDPID=$!
  wait "$JPID"
  kill "$WDPID" 2>/dev/null || true
done

EXPORT_DIR=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1 \
MODEL=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model \
$PY "$EXP" --out "$OUT" --rank 0 --finalize

# Symlink unchanged head_tp0_half.aimodel and embed_tokens_fp16.npy (C1 does not touch lm_head or embed_tokens)
ln -sfn /Users/anemll/tp2deploy/tp0/ane/head_tp0_half.aimodel "$OUT/tp0/ane/head_tp0_half.aimodel"
ln -sfn /Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model/embed_tokens_fp16.npy "$OUT/tp0/embed_tokens_fp16.npy"
```

### 2b. Rank 1 Export on m6b (in parallel with 2a, `~/tp2/model64_c1`)

```zsh
ssh 10.1.12.62 '
set -e
PY=~/tp2/coreai_venv/bin/python
EXP=~/tp2/export_tp2_64l.py
OUT=~/tp2/model64_c1
mkdir -p "$OUT/logs"

for c in 0 1 2 3 4 5 6 7; do
  EXPORT_DIR=~/tp2/src_c1 \
  MODEL=~/tp2/src_model \
  MLP_SILU=tanh \
  $PY "$EXP" --out "$OUT" --rank 1 --chunk "$c" \
    --entries t8,t16,pf64,pf64_8 --wl3a8 --fast-had --lr-i8 --dec-wl3a8 \
    --dec-ane1 4096 --pf-ane1 9216 --pf-chunks1 4096,5120 \
    > "$OUT/logs/c${c}.log" 2>&1 &
  JPID=$!
  ~/pp2/tools/swap_watchdog.sh "$JPID" 1024 "$OUT/logs/c${c}.wd.log" &
  WDPID=$!
  wait "$JPID"
  kill "$WDPID" 2>/dev/null || true
done

EXPORT_DIR=~/tp2/src_c1 \
MODEL=~/tp2/src_model \
$PY "$EXP" --out "$OUT" --rank 1 --finalize

# Symlink unchanged head_tp1_half.aimodel and embed_tokens_fp16.npy
ln -sfn ~/tp2/model64_sa_4k/tp1/ane/head_tp1_half.aimodel "$OUT/tp1/ane/head_tp1_half.aimodel"
ln -sfn ~/tp2/src_model/embed_tokens_fp16.npy "$OUT/tp1/embed_tokens_fp16.npy"
'
```

*(If a future checkpoint ever modifies `lm_head.safetensors`, omit the `head_tp{0,1}_half.aimodel` symlinks and run `export_tp2_64l.py --out "$OUT" --head` instead, then copy `tp0/ane/head_tp0_half.aimodel` to m6.)*

### 2c. Verify Exported Manifests & Shapes

Confirm on both Macs:
- `tp0/manifest.json` has `ane_ch: 3072`, `gpu_ch: 5120`, `pf_ane_ch: 8192`, `pf_gpu_ch: 0`, `t_entries: ["t8","t16","pf64","pf64_8"]`, MLP `rank: 32`, Attn `rank: 64`.
- `tp1/manifest.json` has `ane_ch: 4096`, `gpu_ch: 5120`, `pf_ane_ch: 9216`, `pf_gpu_ch: 0`, `t_entries: ["t8","t16","pf64","pf64_8"]`, MLP `rank: 32`, Attn `rank: 64`.
- `embed_tokens_fp16.npy` and `ane/head_tp{0,1}_half.aimodel` resolve cleanly on both Macs.

---

## Step 3: Convert the New Drafter(s) (Job B GPTQ Primary + Job D QAT Comparison)

**Critical TP2 requirement:** Always set **`NO_HEAD=1`** when running `coreai/dflash2_coreai_build.py`!
In `TP2_ONLY`, the server loads `dflash2_lut4_gptq_nohead.aimodel` and runs the drafter's head via our distributed 2-ANE **`TP2_OP_DRAFT_HEAD`** (`head_tp0_half` on m6 || `head_tp1_half` on m6b, ~2.2 ms instead of ~6 ms on one Mac).

Always use **separate `OUT` directories** for Job B (GPTQ) and Job D (QAT) because `dflash2_coreai_build.py` writes the same output basename (`dflash2_lut4_gptq_nohead.aimodel` + `.json`).

### 3a. Primary Drafter: Job B LUT4 GPTQ

```zsh
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
BUILD=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02/coreai/dflash2_coreai_build.py
OUT_B=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/drafter/c1_jobB_gptq
DRAFTER_BF16=<path to Job B BF16 checkpoint dir>
DRAFT_EXP_B=<path to Job B LUT4 GPTQ export dir>
TARGET_EXP=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1
MODEL_DIR=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model

mkdir -p "$OUT_B"
NO_HEAD=1 \
DRAFTER="$DRAFTER_BF16" \
DRAFT_EXPORT="$DRAFT_EXP_B" \
TARGET_EXPORT="$TARGET_EXP" \
MODEL="$MODEL_DIR" \
OUT="$OUT_B" \
  $PY "$BUILD"

# Copy required serving sidecars into OUT_B
cp -p "$DRAFTER_BF16/config.json" "$OUT_B/config.json"
cp -p "$DRAFTER_BF16/selector.safetensors" "$OUT_B/selector.safetensors"   # or Job B selector codebooks file
cp -p /Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/drafter/all3/head_normw_fp16.npy "$OUT_B/head_normw_fp16.npy"
```

Verify `$OUT_B/dflash2_lut4_gptq_nohead.json` confirms:
- target taps: `[5, 19, 33, 47, 61]`
- draft block size `T = 8`
- drafter window `W = 2048`

### 3b. Optional Comparison Drafter: Job D LUT4 QAT

```zsh
OUT_D=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/drafter/c1_jobD_qat
DRAFT_EXP_D=<path to Job D LUT4 QAT export dir>

mkdir -p "$OUT_D"
NO_HEAD=1 \
DRAFTER="$DRAFTER_BF16" \
DRAFT_EXPORT="$DRAFT_EXP_D" \
TARGET_EXPORT="$TARGET_EXP" \
MODEL="$MODEL_DIR" \
OUT="$OUT_D" \
  $PY "$BUILD"

cp -p "$DRAFTER_BF16/config.json" "$OUT_D/config.json"
cp -p "$DRAFTER_BF16/selector.safetensors" "$OUT_D/selector.safetensors"
cp -p /Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/drafter/all3/head_normw_fp16.npy "$OUT_D/head_normw_fp16.npy"
```

*(Note: if `head_normw_fp16.npy` ever changes with a new base checkpoint, regenerate it as `(1.0 + ck["model.language_model.norm.weight"].float()).numpy().astype(np.float16)`.)*

---

## Step 4: Compile, Journal, and Benchmark on the Archived `100.8 tok/s + 1,112 tok/s` TP2 Runtime

1. **Check disk & locks:**
   - Verify `df -h /` has `>= 50 GiB` free on m6 before cold ANE compile (~90 s one-time compile per Mac; warm starts take `3 s`).
   - Run `$S/gate_8765.sh` and acquire locks (`$S/lock.sh acquire 8765 ...` and `m6b-ane`).
2. **Ensure `tp2osrv` has the archived `e558d90` binaries** (from `/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/archive_100tps_1100pf/` on m6 and `~/tp2/deploy_pf64_archive_100tps_1100pf/` on m6b).
3. **Start TP2 workers** against C1 (automatically journals all 9 Core AI packages on both Macs via `jr_m6.py` and `~/pp2/tools/jrnl.py`):

```zsh
TP2O_T=16 \
TP2O_M6_MODEL=/Users/anemll/tp2deploy/model64_c1/tp0 \
TP2O_M6B_MODEL=/Users/anemll/tp2/model64_c1/tp1 \
  /Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/tp2/start_workers.sh
```

Wait until Rank 0 prints `WORKER R0: READY ... (T=16 dyn_t8=1 emb_ids=1 pf64=1 pf4096=1 topk_rdma=1 ...)` and Rank 1 prints `WORKER R1: ready ...`, with `x512 zero-copy on ANE IOSurface = 8/8` on both Macs.

4. **Start Forge (`TP2_ONLY=1`) pointing at the new Job B GPTQ drafter** (override `DRAFT` / `DRAFTER` env or pass `--draft` / `--drafter` to `start_tp2_only.sh`):

```zsh
DRAFT="$OUT_B/dflash2_lut4_gptq_nohead.aimodel" \
DRAFTER="$OUT_B" \
  /Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/start_tp2_only.sh
```

*(Check `v8_server_tree_pp2.sh` reads `DRAFT`/`DRAFTER` env or pass `--draft "$OUT_B/dflash2_lut4_gptq_nohead.aimodel" --drafter "$OUT_B"` directly; confirm banner logs `connected=True T=16 dyn_t8=1 pf64=1 pf4096=1 emb_ids=1 draft_head=1 topk_rdma=1 async_cm=1 draft_gap=0.0ms`.)*

5. **Benchmark & Compare (Job B GPTQ vs optional Job D QAT):**
   - Run cold 32K (`realistic_v1.json 32k 1`) first on a cool SoC -> expect **`>= 1,100 tok/s`** cold 32K prefill and **`>= 90 tok/s`** 32K code decode.
   - Run 2K smoke (`smoke_2k_v1.json 2k 1,8`) -> expect **`>= 100 tok/s`** 2K code decode (`T=8`) and improved acceptance / **`>= 35 tok/s`** 2K chat decode (`T=16`), with even lower verify latency than `model64_pf2048` thanks to C1's `R_LR=32` MLP factors!
   - If comparing Job D QAT, restart only `v8_server` pointing at `$OUT_D` (no need to restart TP2 workers!).
6. **Restore & Release Locks (if testing in a gated window):**
   - Restore `C/tp2srv`, verify alive 30 s, pass smoke (`56bff81f2fcd1d89`), release `m6b-ane` and `8765` locks, and record raw logs + results in `HANDOFF.md`.
