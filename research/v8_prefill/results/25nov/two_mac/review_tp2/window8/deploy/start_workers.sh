#!/bin/zsh
# TP2 verify workers for the served forge (tp2srv, 26 Nov 2026): rank 1 on m6b, rank 0 on m6, each with its
# tp2_rdma_helper over POSIX shm. Builds are pinned to Neon's 3328ab1 (tp2srv/tp2/src, m6b ~/tp2/deploy).
# Fixes over Neon's start_tp2_workers.sh: peer 10.1.12.62 (192.168.100.2 is not a route here), m6's own Core AI
# bridge dylib, deploy-only socket / shm / port names, Core AI loads journaled on both Macs, own session per process.
# Exit 0 = rank 0 printed READY. Stop with stop_workers.sh.
set -u
D=/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2srv/tp2
RB=/Users/anemll/tp2/deploy
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
JR=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/review_tp2/jr_m6.py
M6CAI=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/coreai/swift_bridge/libcoreai_bridge.dylib
M6_MODEL=/Volumes/SSD4TB/anemll-forge-research/tp2_sa_4k_64l/tp0
M6B_MODEL=/Users/anemll/tp2/model64_sa_4k/tp1
T=8; LMAX=98304; MSG=$((5120 * T * 2)); PORT=19610
SOCK=/tmp/tp2srv_r0.sock; CTRL=/tp2srv_ctrl_r0; SH0=/tp2srv_rdma_r0; SH1=/tp2srv_rdma_r1
P6=($M6_MODEL/ane/tp0_ffn4k_L{00-07,08-15,16-23,24-31,32-39,40-47,48-55,56-63}.aimodel $M6_MODEL/ane/head_tp0_half.aimodel)
PB=($M6B_MODEL/ane/tp1_ffn5k_L{00-07,08-15,16-23,24-31,32-39,40-47,48-55,56-63}.aimodel $M6B_MODEL/ane/head_tp1_half.aimodel)
say() { echo "$(date +%T) workers: $*"; }
pgrep -f "tp2_worker --rank" >/dev/null && { say "a tp2_worker already runs on m6"; exit 1; }
"${SSH[@]}" 'pgrep -fl "tp2_worker --rank|dual_replica" && exit 1 || exit 0' || { say "m6b busy (worker or replica running)"; exit 1; }

A6=($($PY $JR attempt $D/bin/tp2_worker tp2srv "${P6[@]}"))
AB=($("${SSH[@]}" "JRNL_PY=$RB/tp2_worker $PY ~/pp2/tools/jrnl.py attempt tp2srv ${PB[*]}"))
say "journal attempts m6 ${#A6[@]} m6b ${#AB[@]}"

"${SSH[@]}" "mkdir -p $RB/logs && cd $RB && $PY - <<'PYEOF'
import os, subprocess
env = dict(os.environ, TP2_HELPER_TIMEOUT_S='0', MPSGRAPH_ANE_BONDED_COMPILE_MODE='2',
           CAI_DYLIB=os.path.expanduser('~/tp2_mlp/src/build/libcoreai_bridge.dylib'))
w = '$RB'
hp = subprocess.Popen([w + '/tp2_rdma_helper', '$SH1', 'rdma_en2', 'listen', '$PORT', '$MSG'], stdout=open(w + '/logs/helper_r1.log', 'w'),
                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
wp = subprocess.Popen([w + '/tp2_worker', '--rank', '1', '--metal', w + '/tp2_mix_v2.metal', '--model', '$M6B_MODEL', '--shm', '$SH1',
                       '--T', '$T', '--Lmax', '$LMAX'], stdout=open(w + '/logs/worker_r1.log', 'w'), stderr=subprocess.STDOUT,
                      stdin=subprocess.DEVNULL, start_new_session=True, env=env)
open(w + '/logs/r1.pids', 'w').write(f'{hp.pid} {wp.pid}\n'); print(f'm6b helper {hp.pid} worker {wp.pid}')
PYEOF"
sleep 1
$PY - <<PYEOF
import os, subprocess
env = dict(os.environ, TP2_HELPER_TIMEOUT_S='0', MPSGRAPH_ANE_BONDED_COMPILE_MODE='2', CAI_DYLIB='$M6CAI')
d = '$D'
hp = subprocess.Popen([d + '/bin/tp2_rdma_helper', '$SH0', 'rdma_en3', '10.1.12.62', '$PORT', '$MSG'], stdout=open(d + '/logs/helper_r0.log', 'w'),
                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
wp = subprocess.Popen([d + '/bin/tp2_worker', '--rank', '0', '--metal', d + '/bin/tp2_mix_v2.metal', '--model', '$M6_MODEL', '--shm', '$SH0',
                       '--T', '$T', '--Lmax', '$LMAX', '--sock', '$SOCK', '--ctrl-shm', '$CTRL'], stdout=open(d + '/logs/worker_r0.log', 'w'),
                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
open(d + '/logs/r0.pids', 'w').write(f'{hp.pid} {wp.pid}\n'); print(f'm6 helper {hp.pid} worker {wp.pid}')
PYEOF
ok=failed
for i in {1..300}; do
  grep -q "WORKER R0: READY" $D/logs/worker_r0.log 2>/dev/null && { ok=ok; break; }
  read hp wp < $D/logs/r0.pids; kill -0 $wp 2>/dev/null || break
  sleep 1
done
say "rank 0: $ok after ${i} s"; tail -3 $D/logs/worker_r0.log; "${SSH[@]}" "tail -3 $RB/logs/worker_r1.log"
i=1; for p in "${P6[@]}"; do $PY $JR result $D/bin/tp2_worker tp2srv $ok ${A6[$i]} $p; i=$((i+1)); done
"${SSH[@]}" "i=1; ids=(${AB[*]}); for p in ${PB[*]}; do JRNL_PY=$RB/tp2_worker $PY ~/pp2/tools/jrnl.py result tp2srv $ok \${ids[\$i]} \$p; i=\$((i+1)); done"
[ $ok = ok ]
