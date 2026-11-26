#!/bin/zsh
# Gate T1b on m6b using official lock.sh, replica.sh, swap_watchdog.sh, and ~/tp2/ workdir (HANDOFF.md rules).
set -euo pipefail
S="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts"
ROOT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2"
SRC="$ROOT/research/v8_prefill/pipe/tp2"
OUT="$ROOT/research/v8_prefill/results/25nov/tp2/t1b"
HOST="10.1.12.62"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostKeyAlias=m6b.local "$HOST")
mkdir -p "$OUT"

echo "== [1/3] Syncing T1b probe to m6b:~/tp2/ and compiling =="
"${SSH[@]}" "mkdir -p ~/tp2/logs"
rsync -az -e "ssh -o HostKeyAlias=m6b.local" "$SRC/t1b_mem_plist.m" "$HOST:~/tp2/"
"${SSH[@]}" 'cd ~/tp2 && xcrun clang -O2 -Wall -fobjc-arc -framework Foundation -framework IOSurface -lrdma -o t1b_probe t1b_mem_plist.m'

echo "== [2/3] Acquiring official m6b-ane lock and pausing dual_replica =="
"$S/lock.sh" acquire m6b-ane neon "T1b wired footprint, bonded-only plist, Core AI RDMA"
cleanup() {
  echo "== Restoring dual_replica and releasing m6b-ane lock =="
  "$S/replica.sh" start neon || true
  "$S/lock.sh" release m6b-ane neon || true
}
trap cleanup EXIT

"$S/replica.sh" stop neon

echo "== [3/3] Running T1b probes on m6b (fresh process per mode, swap watchdog armed, jrnl.py logged) =="
"${SSH[@]}" 'set -euo pipefail
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
LOG=~/tp2/logs/t1b_run.log
WLOG=~/tp2/logs/t1b_swap.log
M=~/tp2_t1/models/mlp_full4_omul_T8.mlmodelc
M1=~/tp2_t1/models/mlp_tp0_omul_T8.mlmodelc
~/pp2/tools/swap_watchdog.sh $$ 1024 "$WLOG" >/dev/null 2>&1 &
WPID=$!
trap "kill $WPID 2>/dev/null || true" EXIT
sleep 0.2

# Journal private _ANEInMemoryModel compiles under ~/tp2/t1b_probe (HANDOFF.md Rule 7)
ids=($(JRNL_PY=~/tp2/t1b_probe "$PY" ~/pp2/tools/jrnl.py attempt t1b_probe "$M1" "$M"))
ok=failed
{
  echo "=== T1b RUN ON $(hostname) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  head -n 2 "$WLOG" 2>/dev/null || true
  echo "--- 0. ANE framework option keys ---"
  ~/tp2/t1b_probe --keys || true

  echo "--- 1. Core AI cai_buffer_address ibv_reg_mr check ---"
  ~/tp2/t1b_probe --coreai-rdma ~/tp2_mlp/src/build/libcoreai_bridge.dylib rdma_en2 || true

  echo "--- 2. Single-flavor bonded-only plist check on mlp_tp0 (50.7 MiB, iters=500) ---"
  for mode in default nonbonded copt_direct plist_desc plist_file plist_net plist_both plist_nested; do
    ~/tp2/t1b_probe --mode "$mode" "$M1" 500 || true
  done

  echo "--- 3. Wired + external memory check on mlp_full4 (383 MiB weights, fresh process per mode, iters=200) ---"
  for mode in nonbonded default plist_file plist_net plist_desc plist_both; do
    ~/tp2/t1b_probe --mode "$mode" "$M" 200 || true
  done

  echo "--- 4. aned RSS + df -h / ---"
  ps -o pid,rss,vsz,comm -p $(pgrep aned) || true
  df -h / | tail -n 1
} 2>&1 | tee "$LOG"
ok=ok
JRNL_PY=~/tp2/t1b_probe "$PY" ~/pp2/tools/jrnl.py result t1b_probe "$ok" "${ids[1]}" "$M1"
JRNL_PY=~/tp2/t1b_probe "$PY" ~/pp2/tools/jrnl.py result t1b_probe "$ok" "${ids[2]}" "$M"
'

rsync -az -e "ssh -o HostKeyAlias=m6b.local" "$HOST:~/tp2/logs/t1b_run.log" "$OUT/"
echo "DONE. Raw log in $OUT/t1b_run.log"
