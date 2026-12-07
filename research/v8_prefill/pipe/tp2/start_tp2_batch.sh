#!/bin/zsh
# Launch 2-Mac RDMA TP2 Continuous-Batching C=1/2/4 Server (m6 Rank 0 + m6b Rank 1 -> port 8765).
#
# Usage:
#   zsh research/v8_prefill/pipe/tp2/start_tp2_batch.sh          # build, start workers + server
#   zsh research/v8_prefill/pipe/tp2/start_tp2_batch.sh --stop   # stop workers + server on both Macs
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PIPE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$PIPE_DIR/../../.." && pwd)"
PY="${PY:-$REPO_DIR/.venv/bin/python}"

BIND_HOST="${BIND_HOST:-0.0.0.0}"
PORT="${PORT:-8765}"
SLOTS="${SLOTS:-4}"
LMAX="${LMAX:-98304}"
KV_POOL="${KV_POOL:-229376}"
PREFILL_CHUNK="${PREFILL_CHUNK:-2048}"
PREFILL_DUTY="${PREFILL_DUTY:-0.4}"
RDMA_PORT="${RDMA_PORT:-19620}"
MSG_BYTES=81920  # T=8 base msg; T=16 & B=2 use pipelined EXCH16 (2 x 81920 B)

M6_RDMA="${M6_RDMA:-rdma_en7}"
M6B_RDMA="${M6B_RDMA:-rdma_en2}"
M6B_IP="${M6B_IP:-10.1.12.62}"
M6B_HOST="${M6B_HOST:-m6b.local}"
M6B_SSH=(ssh -o HostKeyAlias="$M6B_HOST" -o BatchMode=yes "$M6B_IP")
TP2_PROFILE="${TP2_PROFILE:-0}"
TP2_T32_MODE="${TP2_T32_MODE:-1}"
TP2_RDMA_Q8="${TP2_RDMA_Q8:-2}"
TP2_T32_SP="${TP2_T32_SP:-16}"
TP2_INLINE_CM4="${TP2_INLINE_CM4:-1}"
TP2_Q8_THREADS="${TP2_Q8_THREADS:-2}"
TP2_PF_Q6="${TP2_PF_Q6:-1}"
TP2_ATTN_TK="${TP2_ATTN_TK:-0}"

M6_MODEL="${M6_MODEL:-/Users/anemll/tp2deploy/model64_c1_gpu8k/tp0}"
M6_DRAFTER="${M6_DRAFTER:-/Users/anemll/tp2deploy/drafter_tp2_bal/tp0}"
M6B_MODEL="${M6B_MODEL:-/Users/anemll/tp2/model64_c1_gpu8k/tp1}"
M6B_DRAFTER="${M6B_DRAFTER:-/Users/anemll/tp2/drafter_tp2_bal/tp1}"
M6_CAI="${M6_CAI:-$REPO_DIR/coreai/swift_bridge/libcoreai_bridge.dylib}"

B="${B:-/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K}"
HF_DIR="${HF_DIR:-$B/model}"
MODEL_DIR="${MODEL_DIR:-$B/coreai/m6-192k}"
DRAFTER_DIR="${DRAFTER_DIR:-$B/drafter/c1_jobB_gptq}"
DRAFT_PKG="${DRAFT_PKG:-$DRAFTER_DIR/dflash2_lut4_gptq_nohead.aimodel}"

BUILD_M6="/tmp/tp2_batch_bin"
LOG_M6="/tmp/tp2_batch_logs"
SOCK="${TP2_SOCK:-/tmp/tp2b_r0.sock}"
CTRL_SHM="${TP2_CTRL_SHM:-/tp2b_ctrl_r0}"
RDMA_SHM_R0="/tp2b_rdma_r0"
RDMA_SHM_R1="/tp2b_rdma_r1"

stop_all() {
    echo "=== Stopping TP2 batch server & workers on m6 and m6b ==="
    if [[ -f "$LOG_M6/server.pid" ]]; then
        kill "$(cat "$LOG_M6/server.pid")" 2>/dev/null || true
        rm -f "$LOG_M6/server.pid"
    fi
    if [[ -f "$LOG_M6/r0.pids" ]]; then
        kill $(cat "$LOG_M6/r0.pids") 2>/dev/null || true
        rm -f "$LOG_M6/r0.pids"
    fi
    pkill -f "v8_server.py.*--port $PORT" 2>/dev/null || true
    pkill -f "tp2_worker.*$SOCK" 2>/dev/null || true
    pkill -f "tp2_rdma_helper.*$RDMA_SHM_R0" 2>/dev/null || true
    rm -f "$SOCK"
    "${M6B_SSH[@]}" "
        if [ -f ~/tp2/worker/logs/r1_batch.pids ]; then
            kill \$(cat ~/tp2/worker/logs/r1_batch.pids) 2>/dev/null || true
            rm -f ~/tp2/worker/logs/r1_batch.pids
        fi
        pkill -f 'tp2_worker.*$RDMA_SHM_R1' 2>/dev/null || true
        pkill -f 'tp2_rdma_helper.*$RDMA_SHM_R1' 2>/dev/null || true
    " 2>/dev/null || true
}

if [[ "${1:-}" == "--stop" ]]; then
    stop_all
    exit 0
fi

stop_all
sleep 1
mkdir -p "$BUILD_M6" "$LOG_M6"

echo "=== [1/4] Building tp2_rdma_helper & tp2_worker on m6 and m6b ==="
xcrun clang -O3 -Wall -lrdma -o "$BUILD_M6/tp2_rdma_helper" "$SCRIPT_DIR/tp2_rdma_helper.c"
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
    -o "$BUILD_M6/tp2_worker" "$SCRIPT_DIR/tp2_worker.m"

rsync -aL -e "ssh -o HostKeyAlias=m6b.local" \
    "$SCRIPT_DIR/tp2_ipc.h" "$SCRIPT_DIR/tp2_rdma_helper.c" "$SCRIPT_DIR/tp2_worker.m" "$SCRIPT_DIR/tp2_mix_v2.metal" \
    "$M6B_IP:~/tp2/worker/"
"${M6B_SSH[@]}" '
set -e
cd ~/tp2/worker
xcrun clang -O3 -Wall -lrdma -o tp2_rdma_helper tp2_rdma_helper.c
xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
    -o tp2_worker tp2_worker.m
'

echo "=== [2/4] Starting Rank 1 helper + worker on m6b ($M6B_RDMA, T=16, slots=$SLOTS, Lmax=$LMAX) ==="
"${M6B_SSH[@]}" "
if [ -x ~/tp2/worker/ane_unlock ] && [ -d ~/tp2/t1/models/mlp_tp1_omul_T8.mlmodelc ]; then
    ~/tp2/worker/ane_unlock ~/tp2/t1/models/mlp_tp1_omul_T8.mlmodelc 25 >/dev/null 2>&1 || true
fi
python3 - <<'PY'
import os, subprocess
wdir = os.path.expanduser('~/tp2/worker')
os.makedirs(f'{wdir}/logs', exist_ok=True)
env = dict(os.environ)
env['TP2_HELPER_TIMEOUT_S'] = '0'
env['TP2_PROFILE'] = '$TP2_PROFILE'
env['TP2_T32_MODE'] = '$TP2_T32_MODE'
env['TP2_RDMA_Q8'] = '$TP2_RDMA_Q8'
env['TP2_T32_SP'] = '$TP2_T32_SP'
env['TP2_INLINE_CM4'] = '$TP2_INLINE_CM4'
env['TP2_Q8_THREADS'] = '$TP2_Q8_THREADS'
env['TP2_PF_Q6'] = '$TP2_PF_Q6'
env['TP2_ATTN_TK'] = '$TP2_ATTN_TK'
env['MPSGRAPH_ANE_BONDED_COMPILE_MODE'] = '2'
env['CAI_DYLIB'] = os.path.expanduser('~/tp2_mlp/src/build/libcoreai_bridge.dylib')
hlog = open(f'{wdir}/logs/helper_r1_batch.log', 'w')
wlog = open(f'{wdir}/logs/worker_r1_batch.log', 'w')
hp = subprocess.Popen(
    [f'{wdir}/tp2_rdma_helper', '$RDMA_SHM_R1', '$M6B_RDMA', 'listen', '$RDMA_PORT', '$MSG_BYTES'],
    stdout=hlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env
)
wp = subprocess.Popen(
    [f'{wdir}/tp2_worker', '--rank', '1', '--metal', f'{wdir}/tp2_mix_v2.metal',
     '--model', '$M6B_MODEL', '--drafter', '$M6B_DRAFTER',
     '--shm', '$RDMA_SHM_R1', '--T', '16', '--slots', '$SLOTS', '--Lmax', '$LMAX'],
    stdout=wlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env
)
open(f'{wdir}/logs/r1_batch.pids', 'w').write(f'{hp.pid} {wp.pid}\n')
print(f'm6b started: helper={hp.pid} worker={wp.pid}')
PY
"
sleep 1

echo "=== [3/4] Starting Rank 0 helper + worker on m6 ($M6_RDMA -> $M6B_IP:$RDMA_PORT, T=16, slots=$SLOTS, Lmax=$LMAX) ==="
python3 - <<PY
import os, subprocess
env = dict(os.environ)
env['TP2_HELPER_TIMEOUT_S'] = '0'
env['TP2_PROFILE'] = '$TP2_PROFILE'
env['TP2_T32_MODE'] = '$TP2_T32_MODE'
env['TP2_RDMA_Q8'] = '$TP2_RDMA_Q8'
env['TP2_T32_SP'] = '$TP2_T32_SP'
env['TP2_INLINE_CM4'] = '$TP2_INLINE_CM4'
env['TP2_Q8_THREADS'] = '$TP2_Q8_THREADS'
env['TP2_PF_Q6'] = '$TP2_PF_Q6'
env['TP2_ATTN_TK'] = '$TP2_ATTN_TK'
env['MPSGRAPH_ANE_BONDED_COMPILE_MODE'] = '2'
env['CAI_DYLIB'] = '$M6_CAI'
hlog = open('$LOG_M6/helper_r0.log', 'w')
wlog = open('$LOG_M6/worker_r0.log', 'w')
hp = subprocess.Popen(
    ['$BUILD_M6/tp2_rdma_helper', '$RDMA_SHM_R0', '$M6_RDMA', '$M6B_IP', '$RDMA_PORT', '$MSG_BYTES'],
    stdout=hlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env
)
wp = subprocess.Popen(
    ['$BUILD_M6/tp2_worker', '--rank', '0', '--metal', '$SCRIPT_DIR/tp2_mix_v2.metal',
     '--model', '$M6_MODEL', '--drafter', '$M6_DRAFTER',
     '--shm', '$RDMA_SHM_R0', '--T', '16', '--slots', '$SLOTS', '--Lmax', '$LMAX',
     '--sock', '$SOCK', '--ctrl-shm', '$CTRL_SHM'],
    stdout=wlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env
)
open('$LOG_M6/r0.pids', 'w').write(f'{hp.pid} {wp.pid}\n')
print(f'm6 started: helper={hp.pid} worker={wp.pid}')
PY

echo "Waiting for BOTH Rank 0 (m6) and Rank 1 (m6b) workers READY ..."
ready_r0=0
ready_r1=0
for i in {1..240}; do
    if [[ "$ready_r0" == "0" ]] && grep -q "WORKER R0: READY" "$LOG_M6/worker_r0.log" 2>/dev/null; then
        ready_r0=1
        echo "  Rank 0 (m6) READY (${i}s)"
    fi
    if [[ "$ready_r1" == "0" ]] && "${M6B_SSH[@]}" "grep -q 'WORKER R1: ready' ~/tp2/worker/logs/worker_r1_batch.log 2>/dev/null"; then
        ready_r1=1
        echo "  Rank 1 (m6b) READY (${i}s)"
    fi
    if [[ "$ready_r0" == "1" && "$ready_r1" == "1" ]]; then
        break
    fi
    sleep 1
done
if [[ "$ready_r0" != "1" || "$ready_r1" != "1" ]]; then
    echo "ERROR: workers not ready within 240s (r0=$ready_r0 r1=$ready_r1)"
    cat "$LOG_M6/helper_r0.log" || true
    cat "$LOG_M6/worker_r0.log" || true
    "${M6B_SSH[@]}" "cat ~/tp2/worker/logs/worker_r1_batch.log" || true
    exit 1
fi
cat "$LOG_M6/worker_r0.log"

echo "=== [4/4] Starting v8_server.py (TP2_ONLY=1, max-batch=$SLOTS, kv-pool=$KV_POOL, port=$PORT) ==="
python3 - <<PY
import os, subprocess
env = dict(os.environ)
env.update({
    'TP2_ONLY': '1',
    'TP2_VERIFY': '1',
    'TP2_GPU_DRAFT': '1',
    'TP2_TREE': os.environ.get('TP2_TREE', '1'),
    'TP2_SAMPLED': os.environ.get('TP2_SAMPLED', '1'),
    'TP2_SOCK': '$SOCK',
    'TP2_CTRL_SHM': '$CTRL_SHM',
    'TP2_PEER_HOST': '$M6B_IP',
    'TP2_PEER_ALIAS': '$M6B_HOST',
    'TP2_PEER_NAME': 'm6b',
    'TP2_LOCAL_NAME': 'm6',
    'DRAFT_RING_SNAP': 'fix',
    'NGRAM_DRAFT': '0',
    'MPSGRAPH_ANE_BONDED_COMPILE_MODE': '2',
    'V8B_PROF': os.environ.get('V8B_PROF', '0'),
})
slog = open('$LOG_M6/v8_server.log', 'w')
sp = subprocess.Popen(
    ['$PY', '$PIPE_DIR/v8_server.py',
     '--hf', '$HF_DIR',
     '--model-dir', '$MODEL_DIR',
     '--ctx', '$LMAX',
     '--host', '$BIND_HOST',
     '--port', '$PORT',
     '--runtime', 'coreai',
     '--kv-cache-dtype', 'auto',
     '--draft', '$DRAFT_PKG',
     '--drafter', '$DRAFTER_DIR',
     '--max-batch', '$SLOTS',
     '--batch-backend', 'tp2',
     '--kv-pool-tokens', '$KV_POOL',
     '--prefill-chunk', '$PREFILL_CHUNK',
     '--prefill-duty', '$PREFILL_DUTY'],
    stdout=slog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env
)
open('$LOG_M6/server.pid', 'w').write(f'{sp.pid}\n')
print(f'server started: pid={sp.pid} log=$LOG_M6/v8_server.log')
PY

for i in {1..120}; do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "=== 2-MAC TP2 C=1/$SLOTS SERVER READY on http://127.0.0.1:$PORT/v1 ==="
        curl -s "http://127.0.0.1:$PORT/health" | python3 -m json.tool
        exit 0
    fi
    sleep 1
done
echo "ERROR: v8_server did not become healthy within 120s"
cat "$LOG_M6/v8_server.log" || true
exit 1
