# Agent Runbook: Convert Qwen3.8-27B Forge C1 + Job B (GPTQ) / Job D (QAT) Drafter and Build Full Core AI + TP2 Server (`100.8 tok/s` Decode + `1,112 tok/s` Cold 32K Prefill)

This runbook gives an agent the complete, self-contained procedure to convert and serve:
- **Target model:** Qwen3.8-27B Forge **C1** (fused LoRA export: 80 shards, 256 FP16 `*.lr_a`/`*.lr_b` pairs; full-attention rank `64`, MLP rank `32`)
- **Primary drafter:** **Job B LUT4 GPTQ** (no-head Core AI package for `TP2_ONLY` + 2-ANE `TP2_OP_DRAFT_HEAD`)
- **Optional comparison drafter:** **Job D LUT4 QAT** (separate output directory)
- **Server & binaries:** Full build from source of `tp2_worker`, `tp2_rdma_helper`, `libtp2_fast_dispatch.dylib`, `tp2_mix_v2.metal`, and `v8_server.py` (`TP2_ONLY=1`), plus optional single-Mac Core AI build (`qwen38_coreai_build.py all`) if standalone single-Mac fallback is also desired.

Target runtime: **Arch 3A 64L `TP2_ONLY`** (`RDMA-tp2` commit `e558d90`+, archived in `/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/archive_100tps_1100pf/`).

## Prerequisites & Hard Rules

1. **Worktree / branch:** `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2` (`RDMA-tp2`, commit `e558d90` or later). Never `git push`. Never edit `C/tp2srv`, `pipe/dual/`, or `pipe/pp2/`.
2. **Python environments (CRITICAL: different venvs for export vs runtime!):**
   - **m6 export / Core AI builder (`coreai_torch`):** `/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python`
   - **m6b export / Core AI builder (`coreai_torch`):** `~/tp2/coreai_venv/bin/python`
   - **m6 runtime (`v8_server.py`, `tree_bench.py`, `jr_m6.py`, `assemble_c1.py`):** `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python`
   - Never `pip install` into any of these venvs.
3. **Core AI bridge dylibs:**
   - m6: `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/coreai/swift_bridge/libcoreai_bridge.dylib`
   - m6b: `~/tp2_mlp/src/build/libcoreai_bridge.dylib`
4. **Internal disk for Rank 0:** m6 Rank 0 models MUST live on m6 internal disk (`/Users/anemll/tp2deploy/...`), never `/Volumes/SSD4TB` (exFAT `mmap` risks `SIGBUS`). Check `df -h /` has **`>= 50 GiB` free** on m6 before any cold Core AI ANE compile so `aned` does not evict served HWX programs.
5. **Link straight to final binary names:** Always link `tp2_worker` and `tp2_rdma_helper` directly to their final paths (never compile to `tp2_worker.new` and `mv`, or Core AI ad-hoc signature identity breaks with `nilError`).
6. **Swap watchdog:** Arm `swap_watchdog.sh <pid> 1024 <log>` on every export/build job on both Macs (m6: `/Volumes/SSD4TB/anemll-forge-research/tools/swap_watchdog.sh`, m6b: `~/pp2/tools/swap_watchdog.sh`).
7. **Locks & Gate:** Before stopping port `8765` or touching m6b ANE, verify `$S/gate_8765.sh` passes (Pi idle), acquire `8765` and `m6b-ane` locks (`$S/lock.sh`), journal every Core AI load (`jr_m6.py` / `~/pp2/tools/jrnl.py`), and restore `C/tp2srv` + smoke `56bff81f2fcd1d89` if running a test window.
8. **Rank compatibility verified:** `export_tp2_64l.py`, `tp2_mix_v2.metal`, and `tp2_worker.m` natively support arbitrary `R_LR` multiples of 32 (`R_LR=32` for C1 MLP, `R_LR=64` for C1 full-attention and base DeltaNet). C1's `R_LR=32` MLP cuts both ANE and GPU FFN LR work vs rank-96.
9. **Do you need `qwen38_coreai_build.py all`?**
   - **NO for `TP2_ONLY=1`!** `TP2_ONLY=1` loads **0 single-Mac target chunks and 0 V8 GPU tables** (`4.77 GB` total RAM on m6); it uses ONLY the TP2 packages from Step 2 (`export_tp2_64l.py`) + the no-head drafter from Step 3 (`dflash2_coreai_build.py`).
   - **YES only if** you also want a standalone single-Mac Core AI build or single-Mac fallback server (see Optional Step 6).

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
import os, shutil
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

base = Path(os.environ["BASE_EXPORT"])
c1 = Path(os.environ["C1_DIR"])
dst = Path(os.environ["DST_EXPORT"])
dst.mkdir(parents=True, exist_ok=True)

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
        expected_r = 64 if is_mixer else 32
        r = v.shape[1] if k.endswith(".lr_a") else v.shape[0]
        assert r == expected_r, f"{src_file.name}:{k} rank {r} != {expected_r}"
        if k.endswith(".lr_a"):
            replaced_pairs += 1
        t_base[k] = v

    save_file(t_base, out_file, metadata=meta)

assert replaced_pairs == 256, f"Expected 256 factor pairs replaced, got {replaced_pairs}"
assert not (dst / "basis.json").exists(), "Unexpected basis.json (must preserve original input basis)"
assert (dst / "lm_head.safetensors").exists(), "Missing lm_head.safetensors"
print(f"OK: assembled C1 export in {dst} ({len(c1_shards)} shards updated, {replaced_pairs} FP16 factor pairs)")
```

Sync `DST_EXPORT` to m6b so both Macs can export their own rank in parallel without cross-copying `.aimodel` packages:

```zsh
rsync -av --delete /Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1/ 10.1.12.62:~/tp2/src_c1/
```

---

## Step 2: Build Core AI ANE + Metal 4.1 GPU TP2 Model in Parallel on Both Macs (`model64_pf2048` Layout)

The latest best TP2 layout (`100.8 tok/s` 2K decode, `90.6 tok/s` 32K decode, `35.4 tok/s` 2K chat, `1,112 tok/s` cold 32K prefill) uses:
- **Entries:** `t8,t16,pf64,pf64_8` (dynamic per-cycle `T=8`/`T=16` decode + `Ffn8_1io` 512-tok/call prefill for `PF4096`)
- **ANE FFN compression:** `--wl3a8 --fast-had --lr-i8 --dec-wl3a8` (100% shared chunk-0 weights between decode and prefill)
- **Rank 0 (m6):** `3K` ANE + `5K` GPU decode / `8K` full-ANE prefill (`--dec-ane0 3072 --pf-ane0 8192 --pf-chunks0 3072,5120`)
- **Rank 1 (m6b):** `4K` ANE + `5K` GPU decode / `9K` full-ANE prefill (`--dec-ane1 4096 --pf-ane1 9216 --pf-chunks1 4096,5120`)
- **Fresh GPU weights:** Do **NOT** pass `--ane-only` and do **NOT** symlink `gpu/` from an older super-adapter! C1 updates both full-attention (`R=64`) and MLP (`R=32`) GPU weights, which `export_tp2_64l.py` exports into `tp{0,1}/gpu/L0..L63` automatically during `--chunk 0..7`.

Copy the latest `export_tp2_64l.py` to m6b:

```zsh
scp /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/research/v8_prefill/pipe/tp2/export_tp2_64l.py 10.1.12.62:~/tp2/export_tp2_64l.py
```

### 2a. Rank 0 Export on m6 (internal disk `/Users/anemll/tp2deploy/model64_c1`)

Run with Pi idle and swap watchdog armed (uses `BPY` with `coreai_torch`; 1 chunk per subprocess for `<5 GB` peak RAM):

```zsh
BPY=/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python
EXP=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/research/v8_prefill/pipe/tp2/export_tp2_64l.py
OUT=/Users/anemll/tp2deploy/model64_c1
mkdir -p "$OUT/logs"

for c in 0 1 2 3 4 5 6 7; do
  EXPORT_DIR=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1 \
  MODEL=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model \
  MLP_SILU=tanh \
  $BPY "$EXP" --out "$OUT" --rank 0 --chunk "$c" \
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
$BPY "$EXP" --out "$OUT" --rank 0 --finalize

# Symlink unchanged head_tp0_half.aimodel and embed_tokens_fp16.npy (C1 does not touch lm_head or embed_tokens)
ln -sfn /Users/anemll/tp2deploy/tp0/ane/head_tp0_half.aimodel "$OUT/tp0/ane/head_tp0_half.aimodel"
ln -sfn /Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model/embed_tokens_fp16.npy "$OUT/tp0/embed_tokens_fp16.npy"
```

### 2b. Rank 1 Export on m6b (in parallel with 2a, `~/tp2/model64_c1`)

```zsh
ssh 10.1.12.62 '
set -e
BPY=~/tp2/coreai_venv/bin/python
EXP=~/tp2/export_tp2_64l.py
OUT=~/tp2/model64_c1
mkdir -p "$OUT/logs"

for c in 0 1 2 3 4 5 6 7; do
  EXPORT_DIR=~/tp2/src_c1 \
  MODEL=~/tp2/src_model \
  MLP_SILU=tanh \
  $BPY "$EXP" --out "$OUT" --rank 1 --chunk "$c" \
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
$BPY "$EXP" --out "$OUT" --rank 1 --finalize

# Symlink unchanged head_tp1_half.aimodel and embed_tokens_fp16.npy
ln -sfn ~/tp2/model64_sa_4k/tp1/ane/head_tp1_half.aimodel "$OUT/tp1/ane/head_tp1_half.aimodel"
ln -sfn ~/tp2/src_model/embed_tokens_fp16.npy "$OUT/tp1/embed_tokens_fp16.npy"
'
```

*(If a future checkpoint ever modifies `lm_head.safetensors`, omit the `head_tp{0,1}_half.aimodel` symlinks and run `$BPY "$EXP" --out "$OUT" --head` instead, then copy `tp0/ane/head_tp0_half.aimodel` to m6.)*

### 2c. Verify Exported Manifests & Shapes

Confirm on both Macs:
- `tp0/manifest.json`: `ane_ch: 3072`, `gpu_ch: 5120`, `pf_ane_ch: 8192`, `pf_gpu_ch: 0`, `t_entries: ["t8","t16","pf64","pf64_8"]`, MLP `rank: 32`, Attn `rank: 64`.
- `tp1/manifest.json`: `ane_ch: 4096`, `gpu_ch: 5120`, `pf_ane_ch: 9216`, `pf_gpu_ch: 0`, `t_entries: ["t8","t16","pf64","pf64_8"]`, MLP `rank: 32`, Attn `rank: 64`.
- `embed_tokens_fp16.npy` and `ane/head_tp{0,1}_half.aimodel` resolve cleanly on both Macs.

---

## Step 3: Build Core AI Drafter Package(s) (Job B GPTQ Primary + Job D QAT Comparison)

**Critical TP2 requirement:** Always set **`NO_HEAD=1`** when running `coreai/dflash2_coreai_build.py` (using `BPY` with `coreai_torch`).
In `TP2_ONLY`, the server loads `dflash2_lut4_gptq_nohead.aimodel` and runs the drafter's head via distributed 2-ANE **`TP2_OP_DRAFT_HEAD`** (`head_tp0_half` on m6 || `head_tp1_half` on m6b, ~2.2 ms instead of ~6 ms on one Mac).

Always use **separate `OUT` directories** for Job B (GPTQ) and Job D (QAT) because `dflash2_coreai_build.py` writes the same output basename (`dflash2_lut4_gptq_nohead.aimodel` + `.json`).

### 3a. Primary Drafter: Job B LUT4 GPTQ

```zsh
BPY=/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python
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
  $BPY "$BUILD"

# Copy required serving sidecars into OUT_B (config.json, Job B selector codebooks, final RMSNorm weight)
cp -p "$DRAFTER_BF16/config.json" "$OUT_B/config.json"
cp -p "$DRAFTER_BF16/selector.safetensors" "$OUT_B/selector.safetensors"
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
  $BPY "$BUILD"

cp -p "$DRAFTER_BF16/config.json" "$OUT_D/config.json"
cp -p "$DRAFTER_BF16/selector.safetensors" "$OUT_D/selector.safetensors"
cp -p /Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/drafter/all3/head_normw_fp16.npy "$OUT_D/head_normw_fp16.npy"
```

*(Note: if `head_normw_fp16.npy` ever changes with a new base checkpoint, regenerate it as `(1.0 + ck["model.language_model.norm.weight"].float()).numpy().astype(np.float16)`.)*

---

## Step 4: Build TP2 Binaries, Fast-Dispatch Dylib, and Server Directory from Source

Compile all native binaries directly to their final paths (zero warnings, Metal 4.1 validated across `T=8,16,64,128,256,512`) and deploy to both `tp2osrv` (m6) and `~/tp2/deploy_pf64/` (m6b root, NOT `bin/`!):

```zsh
set -e
SRC=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/research/v8_prefill/pipe/tp2
DST=/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python

# 1. Build tp2_worker, tp2_rdma_helper, libtp2_fast_dispatch.dylib straight to final names
mkdir -p "$DST/tp2/bin" "$DST/tp2/logs"
clang -O3 -Wall -Wno-unused-function -Wno-unused-variable -fobjc-arc \
  -framework Foundation -framework Metal -framework IOSurface -lm -lpthread \
  "$SRC/tp2_worker.m" -o "$DST/tp2/bin/tp2_worker"
xcrun clang -O3 -Wall -lrdma -o "$DST/tp2/bin/tp2_rdma_helper" "$SRC/tp2_rdma_helper.c"
cp "$SRC/tp2_mix_v2.metal" "$DST/tp2/bin/tp2_mix_v2.metal"

xcrun clang -O3 -Wall -Wextra -shared -fPIC \
  -o "$DST/libtp2_fast_dispatch.dylib" "$SRC/tp2_fast_dispatch.c" -lm
cp "$DST/libtp2_fast_dispatch.dylib" "$DST/tp2/libtp2_fast_dispatch.dylib"

# 2. Sync Python TP2 bridge/verify/fast_dispatch modules to both $DST/ and $DST/tp2/
for f in tp2_verify.py tp2_bridge.py tp2_fast_dispatch.py tp2_fast_dispatch.c; do
  cp "$SRC/$f" "$DST/$f"
  cp "$SRC/$f" "$DST/tp2/$f"
done
$PY -m py_compile "$DST/tp2_verify.py" "$DST/tp2_bridge.py" "$DST/tp2_fast_dispatch.py"

# 3. Deploy Rank 1 binaries + Metal source to m6b (root of ~/tp2/deploy_pf64/, NOT bin/)
ssh 10.1.12.62 'mkdir -p ~/tp2/deploy_pf64/logs'
scp "$DST/tp2/bin/tp2_worker" "$DST/tp2/bin/tp2_rdma_helper" "$DST/tp2/bin/tp2_mix_v2.metal" \
  10.1.12.62:~/tp2/deploy_pf64/
```

*(Alternatively, copy the prebuilt verified `e558d90` binaries directly from `/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/archive_100tps_1100pf/` on m6 and `~/tp2/deploy_pf64_archive_100tps_1100pf/` on m6b.)*

### Drafter Override Warning in `v8_server_tree_pp2.sh`!

In `/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/v8_server_tree_pp2.sh`, line 21 currently hardcodes `--draft $B/drafter/all3/dflash2_lut4_gptq_nohead.aimodel --drafter $B/drafter/all3` **after** `"$@"`, which causes `argparse` to ignore `--draft`/`--drafter` passed via `"$@"`.

Before starting C1 + Job B (or Job D), create a clean launcher `start_tp2_c1.sh` inside `$DST/` (leaving `start_tp2_only.sh` untouched) that invokes `v8_server.py` directly with `DRAFTER_DIR` / `DRAFT_PKG`:

```zsh
#!/bin/zsh
# Launch Forge TP2_ONLY on port 8765 for C1 + configurable drafter (Job B GPTQ or Job D QAT)
set -u
L=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs
P=/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv
B=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K
PORT=${PORT:-8765}
BUILD=${BUILD:-/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa}   # supplies fallback head_T8.aimodel only; 0 target chunks loaded!
DRAFTER_DIR=${DRAFTER_DIR:-$B/drafter/c1_jobB_gptq}
DRAFT_PKG=${DRAFT_PKG:-$DRAFTER_DIR/dflash2_lut4_gptq_nohead.aimodel}

lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1 && { echo "port $PORT in use"; exit 1; }
[ -s $L/v8_server.log ] && mv $L/v8_server.log $L/v8_server.$(date -r $L/v8_server.log +%Y%m%d-%H%M%S).log

env MODEL=$B/model SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 MLP_DS_DYN=0 V3_KV_IN=1 V3_PREFILL=0 \
    EMBED_NPY=$B/model/embed_tokens_fp16.npy RUNTIME=coreai DRAFTER="$DRAFTER_DIR" COREAI_DRAFTER_COMPUTE=ane \
    MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 F8=x QKE=tg TREE=1 TREE_SAMPLED=1 NGRAM_DRAFT=0 DRAFT_RING_SNAP=fix \
    RUNG_SLICE=24,40,48,56 TP2_ONLY=1 TP2_VERIFY=1 TP2_SOCK=/tmp/tp2o_r0.sock TP2_CTRL_SHM=/tp2o_ctrl_r0 \
  /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python "$P/v8_server.py" \
    --hf "$B/model" --model-dir "$BUILD" --ctx ${CTX:-98304} --host 127.0.0.1 --port "$PORT" \
    --runtime coreai --kv-cache-dtype auto --draft "$DRAFT_PKG" --drafter "$DRAFTER_DIR" "$@" \
    > "$L/v8_server.log" 2>&1 &
G=$!
echo "server pid $G (port $PORT, drafter $DRAFTER_DIR, log $L/v8_server.log)"
/Volumes/SSD4TB/anemll-forge-research/tools/forge_watchdog.sh $G ${FORGE_FP_MAX_MB:-12288} "$L/watchdog_v8_server.log" >/dev/null 2>&1 &
wait $G
```

---

## Step 5: Compile, Journal, Launch, and Benchmark

1. **Check disk & locks:**
   - Verify `df -h /` has `>= 50 GiB` free on m6 before cold ANE compile (~90 s one-time compile per Mac; warm restarts take `3 s`).
   - Run `$S/gate_8765.sh` (Pi idle) and acquire locks (`$S/lock.sh acquire 8765 <owner> "..."` and `m6b-ane`).
   - Stop existing server & `C/tp2srv/tp2/stop_workers.sh`.
2. **Start TP2 workers** against C1 (automatically journals all 9 Core AI packages per Mac via `jr_m6.py` and `~/pp2/tools/jrnl.py`):

```zsh
TP2O_T=16 \
TP2O_M6_MODEL=/Users/anemll/tp2deploy/model64_c1/tp0 \
TP2O_M6B_MODEL=/Users/anemll/tp2/model64_c1/tp1 \
  /Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/tp2/start_workers.sh
```

Wait until Rank 0 prints `WORKER R0: READY ... (T=16 dyn_t8=1 emb_ids=1 pf64=1 pf4096=1 topk_rdma=1 ...)` and Rank 1 prints `WORKER R1: ready ...`, with `x512 zero-copy on ANE IOSurface = 8/8` on both Macs.

3. **Start Forge (`TP2_ONLY=1`) in its own session** (`start_new_session=True`), verify alive 15-30 s, and confirm the banner logs:
   `connected=True T=16 dyn_t8=1 pf64=1 pf4096=1 emb_ids=1 draft_head=1 topk_rdma=1 async_cm=1 draft_gap=0.0ms`
4. **Benchmark & Compare (Job B GPTQ primary vs Job D QAT comparison):**
   - Run cold 32K (`realistic_v1.json 32k 1`) first on a cool SoC -> expect **`>= 1,100 tok/s`** cold 32K prefill and **`>= 90 tok/s`** 32K code decode.
   - Run 2K smoke (`smoke_2k_v1.json 2k 1,8`) -> expect **`>= 100 tok/s`** 2K code decode (`T=8`) and **`>= 35 tok/s`** 2K chat decode (`T=16`), with even lower verify latency than `model64_pf2048` thanks to C1's `R_LR=32` MLP factors.
   - To compare Job D QAT, restart only `start_tp2_c1.sh` with `DRAFTER_DIR=$OUT_D` (no need to restart TP2 workers!).
5. **Restore & Release Locks (if testing in a gated window):**
   - Restore `C/tp2srv`, verify alive 30 s, pass smoke (`56bff81f2fcd1d89`), release `m6b-ane` and `8765` locks, and record raw logs + results in `HANDOFF.md`.

---

## Step 6 (Optional): Build Single-Mac Core AI Target (`qwen38_coreai_build.py all`)

**Skip this step for `TP2_ONLY=1`!** Only run this if you also want standalone single-Mac Core AI serving (e.g. `v8_server` fallback when m6b is offline, or single-Mac parity/KL validation).

Follow the existing release recipe (`research/v8_prefill/adapter/build_8k_sa.sh` / `research/v8_prefill/v8/build_dec8ts_all.sh`) pointing `EXPORT_DIR` at the assembled C1 directory:

```zsh
V02=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v02
BPY=/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python
OUT=/Volumes/SSD4TB/anemll-forge-research/c1_single_coreai

cd "$V02"
env MODEL=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model \
    EXPORT_DIR=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1 \
    OUT="$OUT" \
    SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 GDN_FAST=1 \
    ATT_BLOCK=2048 ATT_BLOCK_PREFILL=4096 ATT_INT8MM=s8,s8b,sm8,pvf8 \
    ATT_S8_UNIT=0.25 ATT_S8B_UNIT=0.25 ATT_PF8_UNIT=0.015625 QCONV_INT8=0 KV_KEYS_T=1 \
  nice -n 10 $BPY -u coreai/qwen38_coreai_build.py all --ctx 8192 --pctx 8192 --kv-cache-dtype v8
```

*(For full 96K single-Mac V8 prefill + tree decode, use the `v8/build_dec8ts_all.sh` wrapper with `EXPORT_DIR=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1`, arming `swap_watchdog.sh` and journaling `forge.py compile --follow` with `deploy_journal.py`.)*
