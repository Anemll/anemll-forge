#!/bin/zsh
# Launch persistent 64-layer Arch 3A TP2 verifier daemons on both Macs:
#   - m6b (Rank 1): tp2_rdma_helper (rdma_en2, listen) + tp2_worker (--rank 1)
#   - m6  (Rank 0): tp2_rdma_helper (rdma_en3, connect 192.168.100.2) + tp2_worker (--rank 0)
#
# Usage:
#   zsh research/v8_prefill/pipe/tp2/start_tp2_workers.sh [T=8|16] [Lmax=98304]
#
# NOTE: Must hold m6b-ane lock and have dual_replica stopped on m6b before starting!
set -euo pipefail

T_VAL="${1:-8}"
LMAX="${2:-98304}"
MSG_BYTES=$(( 5120 * T_VAL * 2 ))

WT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2"
TP2="$WT/research/v8_prefill/pipe/tp2"
M6_MODEL="/Volumes/SSD4TB/anemll-forge-research/tp2_sa_4k_64l/tp0"
M6B_MODEL="/Users/anemll/tp2/model64_sa_4k/tp1"
M6_CAI="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/coreai/swift_bridge/libcoreai_bridge.dylib"
JR_M6="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/review_tp2/jr_m6.py"
PY="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python"
BUILD_M6="/tmp/tp2_worker_bin"
LOG_M6="/tmp/tp2_worker_logs"
SOCK="/tmp/tp2_worker_r0.sock"
CTRL_SHM="/tp2_ctrl_r0"
RDMA_SHM_R0="/tp2_rdma_prod_r0"
RDMA_SHM_R1="/tp2_rdma_prod_r1"
PORT=19600
M6B_IP="10.1.12.62"
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)

P6=($M6_MODEL/ane/tp0_ffn4k_L{00-07,08-15,16-23,24-31,32-39,40-47,48-55,56-63}.aimodel $M6_MODEL/ane/head_tp0_half.aimodel)
PB=($M6B_MODEL/ane/tp1_ffn5k_L{00-07,08-15,16-23,24-31,32-39,40-47,48-55,56-63}.aimodel $M6B_MODEL/ane/head_tp1_half.aimodel)

mkdir -p "$BUILD_M6" "$LOG_M6"

echo "=== Building tp2_rdma_helper & tp2_worker on m6 and m6b ==="
xcrun clang -O3 -Wall -lrdma -o "$BUILD_M6/tp2_rdma_helper" "$TP2/tp2_rdma_helper.c"
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
    -o "$BUILD_M6/tp2_worker" "$TP2/tp2_worker.m"

rsync -aL -e "ssh -o HostKeyAlias=m6b.local" \
    "$TP2/tp2_ipc.h" "$TP2/tp2_rdma_helper.c" "$TP2/tp2_worker.m" "$TP2/tp2_mix_v2.metal" \
    10.1.12.62:~/tp2/worker/
"${M6B_SSH[@]}" '
set -e
cd ~/tp2/worker
xcrun clang -O3 -Wall -lrdma -o tp2_rdma_helper tp2_rdma_helper.c
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
    -o tp2_worker tp2_worker.m
'

A6=($($PY $JR_M6 attempt $BUILD_M6/tp2_worker tp2_workers "${P6[@]}"))
AB=($("${M6B_SSH[@]}" "JRNL_PY=/Users/anemll/tp2/worker/tp2_worker $PY ~/pp2/tools/jrnl.py attempt tp2_workers ${PB[*]}"))

echo "=== Starting Rank 1 helper + worker on m6b (rdma_en2, T=$T_VAL, Lmax=$LMAX) ==="
"${M6B_SSH[@]}" "
python3 - <<'PY'
import os, subprocess
os.makedirs(os.path.expanduser('~/tp2/worker/logs'), exist_ok=True)
env = dict(os.environ)
env['TP2_HELPER_TIMEOUT_S'] = '0'
env['MPSGRAPH_ANE_BONDED_COMPILE_MODE'] = '2'
env['CAI_DYLIB'] = os.path.expanduser('~/tp2_mlp/src/build/libcoreai_bridge.dylib')
wdir = os.path.expanduser('~/tp2/worker')
hlog = open(f'{wdir}/logs/helper_r1.log', 'w')
wlog = open(f'{wdir}/logs/worker_r1.log', 'w')
hp = subprocess.Popen(
    [f'{wdir}/tp2_rdma_helper', '$RDMA_SHM_R1', 'rdma_en2', 'listen', '$PORT', '$MSG_BYTES'],
    stdout=hlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env
)
wp = subprocess.Popen(
    [f'{wdir}/tp2_worker', '--rank', '1', '--metal', f'{wdir}/tp2_mix_v2.metal',
     '--model', '$M6B_MODEL', '--shm', '$RDMA_SHM_R1', '--T', '$T_VAL', '--Lmax', '$LMAX'],
    stdout=wlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env
)
open(f'{wdir}/logs/r1.pids', 'w').write(f'{hp.pid} {wp.pid}\n')
print(f'm6b started: helper={hp.pid} worker={wp.pid}')
PY
"
sleep 1

echo "=== Starting Rank 0 helper + worker on m6 (rdma_en3 -> $M6B_IP:$PORT, T=$T_VAL, Lmax=$LMAX) ==="
python3 - <<PY
import os, subprocess
env = dict(os.environ)
env['TP2_HELPER_TIMEOUT_S'] = '0'
env['MPSGRAPH_ANE_BONDED_COMPILE_MODE'] = '2'
env['CAI_DYLIB'] = '$M6_CAI'
hlog = open('$LOG_M6/helper_r0.log', 'w')
wlog = open('$LOG_M6/worker_r0.log', 'w')
hp = subprocess.Popen(
    ['$BUILD_M6/tp2_rdma_helper', '$RDMA_SHM_R0', 'rdma_en3', '$M6B_IP', '$PORT', '$MSG_BYTES'],
    stdout=hlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env
)
wp = subprocess.Popen(
    ['$BUILD_M6/tp2_worker', '--rank', '0', '--metal', '$TP2/tp2_mix_v2.metal',
     '--model', '$M6_MODEL', '--shm', '$RDMA_SHM_R0', '--T', '$T_VAL', '--Lmax', '$LMAX',
     '--sock', '$SOCK', '--ctrl-shm', '$CTRL_SHM'],
    stdout=wlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env
)
open('$LOG_M6/r0.pids', 'w').write(f'{hp.pid} {wp.pid}\n')
print(f'm6 started: helper={hp.pid} worker={wp.pid}')
PY

echo "=== Waiting for Rank 0 worker READY on $SOCK ==="
jok=failed
for i in {1..180}; do
    if grep -q "WORKER R0: READY" "$LOG_M6/worker_r0.log" 2>/dev/null; then
        jok=ok
        break
    fi
    sleep 1
done
for idx in {1..${#P6[@]}}; do
    $PY $JR_M6 result $BUILD_M6/tp2_worker tp2_workers $jok "${A6[$idx]}" "${P6[$idx]}" || true
    "${M6B_SSH[@]}" "JRNL_PY=/Users/anemll/tp2/worker/tp2_worker $PY ~/pp2/tools/jrnl.py result tp2_workers $jok ${AB[$idx]} ${PB[$idx]}" || true
done
if [[ "$jok" == "ok" ]]; then
    cat "$LOG_M6/worker_r0.log"
    echo "=== TP2 WORKERS READY (T=$T_VAL Lmax=$LMAX) ==="
    exit 0
fi
echo "ERROR: worker R0 did not become READY within 180s"
cat "$LOG_M6/helper_r0.log" || true
cat "$LOG_M6/worker_r0.log" || true
exit 1
