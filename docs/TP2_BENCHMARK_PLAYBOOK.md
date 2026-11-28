# TP2 Reproducible Benchmark & Profiling Playbook (Qwen3.8-27B Forge C1)

Use this playbook to run consistent, apples-to-apples **prefill + decode + thinking** benchmarks on the 2-Mac TP2 server (`m6` + `m6b`, port `8765`) and compare directly against single-Mac `sa` (`v8_dec8ts_sa`) and the Round 18 (`r18_sg1`) TP2 reference.

---

## 1. Copy-Paste Prompt for Future Sessions

Paste the block below into any new chat session to reproduce the exact same benchmark suite:

```text
Run the standardized TP2 benchmark playbook from docs/TP2_BENCHMARK_PLAYBOOK.md against the live server on port 8765 (do not restart unless down).

Requirements:
1. Check gate_8765.sh 0 and lock.sh status first. Acquire both locks (8765, m6b-ane) before benchmarking and always release both in an EXIT trap when finished.
2. Check background CPU/GPU load on m6 and m6b (report if Chrome, mactop, or heavy desktop apps are active) and verify pmset -g therm is clean on both Macs.
3. Run tree_bench.py using the exact pinned prompt set:
   /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/bench_tree/realistic_v1.json (expected sha 693e3097d942e5a5).
4. Execute both benchmark passes with --no-power --idle-s 1:
   - Pass A (Standard, --think 0, --max-tokens 320): --rungs 2k,8k,32k,64k,96k (all 9 tasks: humaneval-t0:0/1, mbpp-t0:0, gsm8k-t0:0/1, math500:0, mt-bench-t0:0/1/2).
   - Pass B (Thinking, --think 1, --max-tokens 512): --rungs 2k,8k,32k --tasks 0,3,7 (humaneval-t0:0, gsm8k-t0:0, mt-bench-t0:1).
5. Extract cold prefill TPS from /Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log for 8K (7562 tok), 32K (32138 tok), 64K (64906 tok), and 96K (97674 tok).
6. Report comparison tables vs Single-Mac sa (sa_r2k32k.log, sa_r96k.log) and TP2 Round 18 (r18_sg1) baseline, including tok/s, speedup ratio, tok/verify, ms/cycle (draft/verify), output checksums, and cold prefill tok/s.
```

---

## 2. Canonical Paths & Pinned Inputs

| Resource | Exact Path |
|---|---|
| Python venv | `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python` |
| Benchmark runner | `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/bench_tree/tree_bench.py` |
| Pinned prompt set (`sha 693e3097d942e5a5`) | `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/bench_tree/realistic_v1.json` |
| Single-Mac `sa` 2K + 32K baseline | `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/24nov/adapter/ab96/sa_r2k32k.log` |
| Single-Mac `sa` 96K baseline | `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/24nov/adapter/ab96/sa_r96k.log` |
| Locks & idle gate scripts | `/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts/{lock.sh,gate_8765.sh}` |
| TP2 server & worker deploy (`m6`) | `/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/` |
| TP2 worker deploy (`m6b`) | `ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62` -> `~/tp2/deploy_pf64/` |
| Server log | `/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log` |

### Pinned Task Map in `realistic_v1.json`

| Index | Category | Task ID | Purpose |
|---:|---|---|---|
| `0` | `code` | `humaneval-t0:0` | Cold prefill anchor + code decode |
| `1` | `code` | `humaneval-t0:1` | Code decode (cached prefix) |
| `2` | `code` | `mbpp-t0:0` | Short high-acceptance code decode |
| `3` | `math` | `gsm8k-t0:0` | Math reasoning decode |
| `4` | `math` | `gsm8k-t0:1` | Math reasoning decode |
| `5` | `math` | `27b-prompts_math500128:0` | Competition math decode |
| `6` | `chat` | `mt-bench-t0:0` | Short chat reply (9-17 tok) |
| `7` | `chat` | `mt-bench-t0:1` | Long prose / creative decode (hardest for speculation) |
| `8` | `chat` | `mt-bench-t0:2` | Long prose / chat decode |

---

## 3. Clean-System Pre-Flight Checklist

Desktop GPU/CPU activity on `m6` (such as Chrome helpers, multiple `mactop` instances, or heavy WindowServer redraws) causes a repeatable **~5% slowdown** on both prefill (`1,138 -> 1,080 tok/s` at 32K, `866 -> 813 tok/s` at 96K) and verify. Before running official numbers:

1. Close or minimize Chrome and extra `mactop` / Activity Monitor windows on `m6`.
2. Verify both Macs are thermally clean (`pmset -g therm` reports no warnings) and `gate_8765.sh 0` passes.
3. Verify the server is healthy on port `8765` (`curl -sf http://127.0.0.1:8765/health`).

---

## 4. Exact Server Launch Config (TP2 Round 20c `r20c`)

Only run this if the server or workers need a restart (always hold `8765` and `m6b-ane` locks first):

```zsh
D=/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python

# Stop existing server + workers cleanly
PIDS=$(lsof -tiTCP:8765 -sTCP:LISTEN 2>/dev/null || true)
[ -n "$PIDS" ] && kill $PIDS && sleep 2
$D/tp2/stop_workers.sh || true

# Start Rank 0 (m6) + Rank 1 (m6b) workers (journals Core AI loads on both Macs)
# TP2_R20=1 and TP2_PRE_KV=1 are enabled by default in the Round 20c binary.
TP2O_T=16 \
TP2O_M6_MODEL=/Users/anemll/tp2deploy/model64_c1_gpu8k/tp0 \
TP2O_M6B_MODEL=/Users/anemll/tp2/model64_c1_gpu8k/tp1 \
TP2_KA=1 TP2_KA_N=2500 TP2_DRAFT_SG=1 TP2_R20=1 TP2_PRE_KV=1 TP2_PROFILE=0 \
  $D/tp2/start_workers.sh

# Start Forge C1 + Job B LUT4 GPTQ server detached
$PY -c "
import os, subprocess
env = dict(os.environ,
    TP2_DRAFT_PROF='0',
    TP2_DYN_MIN_DEPTH='6',
    TP2_TOPC='6',
    TP2_TAU='1.2',
    TP2_GPU_DRAFTER='1',
    TP2_EXTEND16='0')
subprocess.Popen(['/bin/zsh', '$D/start_tp2_c1.sh'],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL, start_new_session=True, env=env)
"
for i in {1..60}; do curl -sf http://127.0.0.1:8765/health >/dev/null 2>&1 && break; sleep 1; done
```

---

## 5. Exact One-Shot Benchmark Command

Run this shell script directly (automatically checks the gate, acquires both locks, runs Pass A + Pass B, prints cold prefill rates, and releases both locks on exit):

```zsh
set -euo pipefail
OWNER=${LOCK_OWNER:-neon}
LABEL=${BENCH_LABEL:-tp2_$(date +%Y%m%d_%H%M)}
OUT=${BENCH_OUT:-/tmp/tp2_bench_${LABEL}}
mkdir -p "$OUT"

SCRIPTS=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
V8=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
LOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log

$SCRIPTS/gate_8765.sh 0
$SCRIPTS/lock.sh acquire 8765 "$OWNER" "benchmark $LABEL"
$SCRIPTS/lock.sh acquire m6b-ane "$OWNER" "benchmark $LABEL"
cleanup() {
  $SCRIPTS/lock.sh release 8765 "$OWNER" >/dev/null 2>&1 || true
  $SCRIPTS/lock.sh release m6b-ane "$OWNER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# Pre-flight snapshot
echo "=== PRE-FLIGHT LOAD & THERMALS ===" | tee "$OUT/preflight.log"
ps -Ao pid,pcpu,pmem,comm | sort -k2 -rn | head -n 8 | tee -a "$OUT/preflight.log"
pmset -g therm | tee -a "$OUT/preflight.log"

# Pass A: Full standard suite across 2K, 8K, 32K, 64K, 96K (--think 0, all 9 tasks)
$PY "$V8/bench_tree/tree_bench.py" \
  --port 8765 --prompts "$V8/bench_tree/realistic_v1.json" \
  --rungs 2k,8k,32k,64k,96k --idle-s 1 \
  --label "${LABEL}_std" --max-tokens 320 --no-power \
  --out "$OUT/std_2k_96k.json" 2>&1 | tee "$OUT/std_2k_96k.log"

# Pass B: Thinking mode across 2K, 8K, 32K (humaneval-t0:0, gsm8k-t0:0, mt-bench-t0:1)
$PY "$V8/bench_tree/tree_bench.py" \
  --port 8765 --prompts "$V8/bench_tree/realistic_v1.json" \
  --rungs 2k,8k,32k --tasks 0,3,7 --think 1 --idle-s 1 \
  --label "${LABEL}_think" --max-tokens 512 --no-power \
  --out "$OUT/think_2k_32k.json" 2>&1 | tee "$OUT/think_2k_32k.log"

echo "=== COLD PREFILL RATES FROM v8_server.log ===" | tee "$OUT/prefill_summary.log"
grep -E "prefill: (7562|7598|32138|32174|64906|97674) tok in" "$LOG" | tail -n 12 | tee -a "$OUT/prefill_summary.log"
```

### Fast Smoke Variant (~90s, 2K + 32K only)

If iterating on a kernel or drafter optimization, use `--rungs 2k` (~35s) or `--rungs 2k,32k` (~90s) before running the full 5-rung + thinking sweep (~6 min).

---

## 6. Reference Baselines (Recorded 2026-11-27)

### Cold Prefill Reference (2x TP2 vs New 1x Forge C1 Hybrid `v8_dec8ts_c1`)

| Context | Tokens | 1x C1 Hybrid (`v8_dec8ts_c1`) | 2x TP2 `r18_sg1` (idle `m6`) | 2x TP2 `r20c` (official run) | Speedup (`2x r20c` vs `1x C1`) |
|---|---:|---:|---:|---:|---:|
| **8K** | `7,562` | `13.2 s` (`575 tok/s`) | `6.6 s` (`1,154 tok/s`) | `6.5 s` (`1,166 tok/s`) | **`2.03x`** |
| **32K** | `32,138` | `62.7 s` (`513 tok/s`) | `28.2 s` (`1,138 tok/s`) | `31.3 s` (`1,027 tok/s`) | **`2.00x`** (`2.22x` idle) |
| **64K** | `64,906` | `151.3 s` (`429 tok/s`) | `70.5 s` (`921 tok/s`) | `73.7 s` (`880 tok/s`) | **`2.05x`** (`2.15x` idle) |
| **96K** | `97,674` | `276.0 s` (`354 tok/s`) | `112.7 s` (`866 tok/s`) | `121.1 s` (`807 tok/s`) | **`2.28x`** (`2.45x` idle) |

### Decode Summary: Apples-to-Apples Forge C1 (`2x TP2 r20c` vs `1x C1 Hybrid v8_dec8ts_c1`)

Both `1x C1 Hybrid` and `2x TP2 r20c` run the exact same Forge C1 model (`release_vq3pA_c1`) and Job B LUT4 GPTQ drafter (`c1_jobB_gptq`), with the exact same `realistic_v1.json` prompts (`sha 693e3097d942e5a5`):

| Mode & Rung | 1x C1 Hybrid (`tok/s`) | 2x TP2 `r20c` (`tok/s`) | Weighted Speedup | Per-Task GeoMean | 1x `t/v` | 2x `t/v` |
|---|---:|---:|---:|---:|---:|---:|
| **Standard 2K** (all 9) | `42.44` | **`76.75`** | **`1.81x`** | `1.74x` | `5.003` | `5.244` |
| **Standard 8K** (all 9) | `45.06` | **`81.91`** | **`1.82x`** | **`1.88x`** | `5.243` | `5.690` |
| **Standard 32K** (all 9) | `43.83` | **`79.59`** | **`1.82x`** | `1.71x` | `5.467` | `5.912` |
| **Standard 64K** (all 9) | `34.85` | **`76.93`** | **`2.21x`** | **`1.94x`** | `4.973` | `6.041` |
| **Standard 96K** (all 9)* | `35.18` | **`59.36`** | `1.69x`* | **`1.96x`** | `5.636` | `5.155` |
| **Thinking 2K** (`0,3,7`) | `41.10` | **`75.01`** | **`1.83x`** | **`1.82x`** | `4.975` | `5.292` |
| **Thinking 8K** (`0,3,7`) | `36.37` | **`65.16`** | `1.79x` | **`1.82x`** | `4.276` | `4.873` |
| **Thinking 32K** (`0,3,7`) | `31.38` | **`69.07`** | **`2.20x`** | **`2.12x`** | `4.113` | `5.443` |

*\*At 96K Standard, `2x TP2 r20c` beats `1x C1 Hybrid` by `1.72x` to `2.13x` on every individual task (`1.96x` per-task geomean). The token-weighted SUMMARY shows `1.69x` because `mt-bench-t0:2` stopped at `30` tokens on `1x` (`19.2 tok/s`) vs `320` tokens on `2x` (`33.0 tok/s`), giving low-acceptance prose 10.7x more token weight on `2x`.*

### Decode Reference: Per-Task Breakdown (`--think 0`, tok/s)

| Task | Type | `1x C1` 2K | `2x r20c` 2K | `1x C1` 8K | `2x r20c` 8K | `1x C1` 32K | `2x r20c` 32K | `1x C1` 64K | `2x r20c` 64K | `1x C1` 96K | `2x r20c` 96K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `humaneval-t0:0` | code | `50.1` | `81.0` | `55.8` | `117.6` | `60.5` | `107.6` | `56.5` | `101.8` | `52.7` | `98.2` |
| `humaneval-t0:1` | code | `68.3` | `94.0` | `67.3` | `111.8` | `61.7` | `105.9` | `53.4` | `101.7` | `47.3` | `96.6` |
| `mbpp-t0:0` | code | `64.5` | `111.3` | `55.7` | `112.1` | `54.0` | `98.1` | `48.9` | `92.5` | `48.3` | `96.4` |
| `gsm8k-t0:0` | math | `55.9` | `102.2` | `51.0` | `91.0` | `53.9` | `85.4` | `45.6` | `87.2` | `38.8` | `82.7` |
| `gsm8k-t0:1` | math | `57.3` | `103.9` | `50.8` | `100.8` | `51.4` | `96.9` | `49.3` | `94.0` | `45.9` | `85.7` |
| `math500:0` | math | `58.1` | `104.9` | `51.7` | `91.3` | `50.7` | `89.0` | `43.3` | `83.1` | `37.4` | `78.7` |
| `mt-bench-t0:1` | prose | `25.0` | `48.2` | `23.3` | `37.5` | `21.3` | `34.0` | `19.1` | `36.6` | `17.2` | `34.5` |
| `mt-bench-t0:2` | prose | `23.2` | `44.7` | `25.9` | `55.9` | `36.9` | `58.6` | `19.5` | `45.0` | `19.2` | `33.0` |
| **All-9 SUMMARY** | **weighted** | **`42.44`** | **`76.75` (`1.81x`)** | **`45.06`** | **`81.91` (`1.82x`)** | **`43.83`** | **`79.59` (`1.82x`)** | **`34.85`** | **`76.93` (`2.21x`)** | **`35.18`** | **`59.36` (`1.96x` gm)** |
| *Legacy `sa` ref* | *weighted* | *`40.40`* | *`75.50` (r18)* | - | *`80.89` (r18)* | *`42.32`* | *`77.86` (r18)* | - | *`76.97` (r18)* | *`48.47` (2t)* | *`60.86` (r18)* |

### Decode Reference: Thinking Mode (`--think 1`, `max_tokens=512`, tok/s)

| Task | Type | `1x C1` 2K | `2x r20c` 2K | `1x C1` 8K | `2x r20c` 8K | `1x C1` 32K | `2x r20c` 32K |
|---|---|---:|---:|---:|---:|---:|---:|
| `humaneval-t0:0` | code + `<think>` | `52.3` | `92.1` (`1.76x`) | `41.3` | `76.4` (`1.85x`) | `35.3` | `88.8` (`2.52x`) |
| `gsm8k-t0:0` | math + `<think>` | `63.2` | `110.8` (`1.75x`) | `52.4` | `98.6` (`1.88x`) | `48.1` | `93.9` (`1.95x`) |
| `mt-bench-t0:1` | prose + `<think>` | `24.2` | `47.0` (`1.94x`) | `25.9` | `44.6` (`1.72x`) | `22.6` | `44.0` (`1.95x`) |
| **3-Task SUMMARY** | **weighted** | **`41.10`** | **`75.01` (`1.83x`)** | **`36.37`** | **`65.16` (`1.79x`)** | **`31.38`** | **`69.07` (`2.20x`)** |
