#!/bin/zsh
# Stop the served TP2 workers (tp2srv) on both Macs: QUIT over the control socket, then the recorded pids, then
# pattern kills for anything left. Stop forge first (it holds the client connection).
set -u
D=/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2srv/tp2
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
if [ -S /tmp/tp2srv_r0.sock ]; then
  $PY -c "
import sys; sys.path.insert(0, '$D')
import tp2_verify as tv
c = tv.Tp2Client('/tmp/tp2srv_r0.sock', '/tp2srv_ctrl_r0', timeout=5.0); c.connect(); c.quit(); print('workers: QUIT acknowledged')
" 2>&1 | tail -1
  sleep 2
fi
[ -f $D/logs/r0.pids ] && { read hp wp < $D/logs/r0.pids; kill -TERM $wp $hp 2>/dev/null; rm -f $D/logs/r0.pids; }
"${SSH[@]}" '[ -f ~/tp2/deploy/logs/r1.pids ] && { read hp wp < ~/tp2/deploy/logs/r1.pids; kill -TERM $wp $hp 2>/dev/null; rm -f ~/tp2/deploy/logs/r1.pids; }; sleep 1
  pkill -f "tp2_worker --rank 1"; pkill -f "tp2_rdma_helper /tp2srv_rdma"; pgrep -fl "tp2_worker|tp2_rdma_helper" || echo "workers: m6b clear"'
sleep 1; pkill -f "tp2_worker --rank 0"; pkill -f "tp2_rdma_helper /tp2srv_rdma"
pgrep -fl "tp2_worker|tp2_rdma_helper" || echo "workers: m6 clear"
rm -f /tmp/tp2srv_r0.sock
