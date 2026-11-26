#!/bin/zsh
# Gate T1 + T3a runner on m6b (zero interruption to m6's 8765 server).
# 1. Builds CoreML MIL VQ3 (2x64 + pcs) models on CPU while dual_replica stays up.
# 2. Acquires ~/pp2/m6b_ane.lock on m6b, pauses dual_replica (m6 degrades cleanly to single-Mac),
#    runs parity, T3a IOSurface RDMA check, private non-bonded vs default vs CoreML vs Core AI timing,
#    then ALWAYS restarts dual_replica and releases the lock via trap.
set -euo pipefail
ROOT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2"
SRC="$ROOT/research/v8_prefill/pipe/tp2"
OUT="$ROOT/research/v8_prefill/results/25nov/two_mac/t1_mil_vq3"
HOST="10.1.12.62"
SSH=(ssh -o ConnectTimeout=5 -o HostKeyAlias=m6b.local "$HOST")
mkdir -p "$OUT"

echo "== [1/3] Syncing T1 sources to m6b:~/tp2_t1 =="
"${SSH[@]}" "mkdir -p ~/tp2_t1/models ~/tp2_t1/logs"
rsync -az -e "ssh -o HostKeyAlias=m6b.local" "$SRC/build_t1_mil_vq3.py" "$SRC/t1_bench.m" "$HOST:~/tp2_t1/"

echo "== [2/3] Compiling t1_bench and exporting MIL VQ3 models on m6b (CPU only; dual_replica stays UP) =="
"${SSH[@]}" 'set -euo pipefail
cd ~/tp2_t1
xcrun clang -O2 -Wall -fobjc-arc -framework Foundation -framework IOSurface -framework CoreML -lrdma -o t1_bench t1_bench.m
~/tp2_mlp/venv/bin/python build_t1_mil_vq3.py ~/tp2_t1/models 8 | tee ~/tp2_t1/logs/build.log
'

echo "== [3/3] Acquiring m6b ANE lock, pausing dual_replica, running T1 + T3a bench, restoring replica =="
"${SSH[@]}" 'set -euo pipefail
LOCK=~/pp2/m6b_ane.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "ERROR: $LOCK already held: $(cat "$LOCK/owner" 2>/dev/null || echo unknown)" >&2
  exit 1
fi
echo "neon-t1 pid=$$ $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOCK/owner"

restore_replica() {
  echo "-- Restoring dual_replica on m6b --"
  if ! pgrep -f "dual_replica.py" >/dev/null 2>&1; then
    nohup ~/pp2/start_replica.sh >> ~/pp2/logs/dual_replica.out 2>&1 < /dev/null &
    for i in $(seq 1 60); do
      if lsof -nP -iTCP:18766 -sTCP:LISTEN >/dev/null 2>&1; then
        echo "dual_replica listening on 18766 (after ${i}s)"
        break
      fi
      sleep 1
    done
  fi
  rm -rf "$LOCK"
}
trap restore_replica EXIT

PIDS=$(pgrep -f "dual_replica.py" || true)
if [ -n "$PIDS" ]; then
  echo "Stopping dual_replica pid(s): $PIDS"
  kill $PIDS
  for i in $(seq 1 30); do
    pgrep -f "dual_replica.py" >/dev/null 2>&1 || break
    sleep 0.5
  done
fi

LOG=~/tp2_t1/logs/t1_run.log
M=~/tp2_t1/models
{
  echo "=== T1 + T3a RUN ON $(hostname) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  sw_vers
  echo "--- Gate T3a: ibv_reg_mr on IOSurface ---"
  ~/tp2_t1/t1_bench --rdma-iosurf rdma_en2 || true

  echo "--- CoreML MIL parity check (tp0+tp1 vs full, full vs fp32, pcs vs omul) ---"
  ~/tp2_mlp/venv/bin/python - <<PY
import numpy as np, coremltools as ct
from pathlib import Path
M = Path.home() / "tp2_t1/models"
xr = np.load(M / "x_ref_T8.npy")
y_full_ref = np.load(M / "y_full_ref_T8.npy")
def run(name):
    m = ct.models.CompiledMLModel(str(M / f"{name}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return list(m.predict({"x": xr}).values())[0][0, :, 0, :].astype(np.float32)
yt0 = run("mlp_tp0_omul_T8")
yt1 = run("mlp_tp1_omul_T8")
yf  = run("mlp_full_omul_T8")
yp  = run("mlp_tp0_pcs_T8")
m2 = ct.models.CompiledMLModel(str(M / "mlp_tp0_add_omul_T8.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
yadd = list(m2.predict({"xa": (xr * 0.5).astype(np.float16), "xb": (xr * 0.5).astype(np.float16)}).values())[0][0, :, 0, :].astype(np.float32)
def rel(a, b): return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
print(f"PARITY tp0+tp1 vs full:  rel_rms={rel(yt0+yt1, yf):.6e}  finite={np.isfinite(yf).all()}")
print(f"PARITY full vs fp32_ref: rel_rms={rel(yf, y_full_ref):.6e}")
print(f"PARITY pcs vs omul:      rel_rms={rel(yp, yt0):.6e}")
print(f"PARITY add(0.5x,0.5x):   rel_rms={rel(yadd, yt0):.6e}")
PY

  echo "--- Private _ANEInMemoryModel NON-BONDED (T=8, iters=1500) ---"
  ~/tp2_t1/t1_bench --single "$M/mlp_tp0_omul_T8.mlmodelc" --nonbonded --iters 1500
  ~/tp2_t1/t1_bench --single "$M/mlp_tp1_omul_T8.mlmodelc" --nonbonded --iters 1500
  ~/tp2_t1/t1_bench --single "$M/mlp_full_omul_T8.mlmodelc" --nonbonded --iters 1500
  ~/tp2_t1/t1_bench --single "$M/mlp_tp0_pcs_T8.mlmodelc" --nonbonded --iters 1500
  ~/tp2_t1/t1_bench --single "$M/mlp_tp0_add_omul_T8.mlmodelc" --nonbonded --twoin --iters 1500
  ~/tp2_t1/t1_bench --single "$M/mlp_full4_omul_T8.mlmodelc" --nonbonded --iters 600
  ~/tp2_t1/t1_bench --chain4 "$M/mlp_tp0_L0_omul_T8.mlmodelc" "$M/mlp_tp0_L1_omul_T8.mlmodelc" "$M/mlp_tp0_L2_omul_T8.mlmodelc" "$M/mlp_tp0_L3_omul_T8.mlmodelc" --nonbonded --iters 600

  echo "--- Private _ANEInMemoryModel DEFAULT (bonded+nonbonded, T=8, iters=1500) ---"
  ~/tp2_t1/t1_bench --single "$M/mlp_tp0_omul_T8.mlmodelc" --iters 1500
  ~/tp2_t1/t1_bench --single "$M/mlp_full_omul_T8.mlmodelc" --iters 1500
  ~/tp2_t1/t1_bench --single "$M/mlp_full4_omul_T8.mlmodelc" --iters 600
  ~/tp2_t1/t1_bench --chain4 "$M/mlp_tp0_L0_omul_T8.mlmodelc" "$M/mlp_tp0_L1_omul_T8.mlmodelc" "$M/mlp_tp0_L2_omul_T8.mlmodelc" "$M/mlp_tp0_L3_omul_T8.mlmodelc" --iters 600

  echo "--- Public CoreML MLModel (outputBackings, T=8, iters=1000) ---"
  ~/tp2_t1/t1_bench --coreml "$M/mlp_tp0_omul_T8.mlmodelc" --iters 1000
  ~/tp2_t1/t1_bench --coreml "$M/mlp_full_omul_T8.mlmodelc" --iters 1000

  echo "--- Core AI bonded baseline on same m6b ANE (qwen_vq3/mlp_tp1.aimodel, T=8) ---"
  ~/tp2_mlp/src/build/tp2_mlp -l -H 5120 -m ~/tp2_mlp/qwen_vq3/mlp_tp1.aimodel -e d8 -n 1500
} 2>&1 | tee "$LOG"
'

echo "== Pulling raw logs back to $OUT =="
rsync -az -e "ssh -o HostKeyAlias=m6b.local" "$HOST:~/tp2_t1/logs/" "$HOST:~/tp2_t1/models/build_meta.json" "$OUT/"
echo "DONE. Raw logs in $OUT"
