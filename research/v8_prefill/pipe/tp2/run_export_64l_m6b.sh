#!/bin/zsh
# Full 64-layer Arch 3A TP2 (sa_4k) Export Runner — runs 100% on m6b (zero m6 RAM, zero 8765 impact!).
# Exports 8 chunks x 8 layers + head_tp0_half + head_tp1_half in fresh subprocesses (<5 GB peak RAM each)
# with swap_watchdog.sh + /usr/bin/time -l + disk free guard (>=15 GiB), then syncs tp0 to m6 SSD4TB.
set -euo pipefail

HERE=${0:a:h}
ROOT=$(cd $HERE/../.. && pwd)
RES=$ROOT/results/26nov/tp2/export_64l
mkdir -p $RES
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)
M6_DST=/Volumes/SSD4TB/anemll-forge-research/tp2_sa_4k_64l

echo "=== [1/3] Sync export_tp2_64l.py to m6b ==="
"${M6B_SSH[@]}" "mkdir -p ~/tp2/export64 ~/tp2/model64_sa_4k"
rsync -az -e "ssh -o HostKeyAlias=m6b.local" $HERE/export_tp2_64l.py 10.1.12.62:~/tp2/export64/

echo "=== [2/3] Run 64-layer sa_4k + TP2 half-head export on m6b (fresh subprocess per chunk) ==="
"${M6B_SSH[@]}" 'zsh -s' <<'REMOTE' 2>&1 | tee $RES/m6b_export_64l.log
set -euo pipefail
cd ~/tp2/export64
BUILDPY=~/tp2/coreai_venv/bin/python
WD=~/pp2/tools/swap_watchdog.sh
export EXPORT_DIR=~/tp2/src_sa
export MODEL=~/tp2/src_model
OUT=~/tp2/model64_sa_4k

check_disk() {
  local avail_gb=$(df -g / | awk 'NR==2{print $4}')
  if (( avail_gb < 15 )); then echo "ERROR: disk < 15 GiB ($avail_gb GiB)" >&2; exit 2; fi
}

run_step() {
  local tag=$1; shift
  check_disk
  echo "--- [$(date +%T)] $tag ---"
  /usr/bin/time -l "$@" > ~/tp2/export64/step_${tag}.log 2>&1 &
  local ep=$!
  $WD $ep 1024 ~/tp2/export64/step_${tag}_wd.log >/dev/null 2>&1 &
  local wp=$!
  wait $ep
  kill $wp 2>/dev/null || true
  grep -E "DONE|already exists|peak memory|maximum resident" ~/tp2/export64/step_${tag}.log || tail -n 4 ~/tp2/export64/step_${tag}.log
}

for c in 0 1 2 3 4 5 6 7; do
  run_step chunk_${c} $BUILDPY export_tp2_64l.py --out $OUT --chunk $c
done
run_step heads $BUILDPY export_tp2_64l.py --out $OUT --head
$BUILDPY export_tp2_64l.py --out $OUT --finalize

du -sh $OUT/tp0 $OUT/tp1 $OUT/tp0/ane $OUT/tp0/gpu $OUT/tp1/ane $OUT/tp1/gpu
df -h / | tail -n 1
REMOTE

echo "=== [3/3] Sync Rank 0 (tp0) artifacts from m6b to m6 SSD4TB ($M6_DST/tp0) ==="
mkdir -p $M6_DST/tp0
rsync -a -e "ssh -o HostKeyAlias=m6b.local" 10.1.12.62:~/tp2/model64_sa_4k/tp0/ $M6_DST/tp0/
du -sh $M6_DST/tp0
echo "DONE 64L EXPORT."
