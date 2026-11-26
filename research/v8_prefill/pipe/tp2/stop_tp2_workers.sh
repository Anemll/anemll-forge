#!/bin/zsh
# Cleanly shut down persistent 64-layer Arch 3A TP2 verifier daemons on m6 and m6b.
set -euo pipefail

SOCK="${TP2_SOCK:-/tmp/tp2_worker_r0.sock}"
CTRL_SHM="${TP2_CTRL_SHM:-/tp2_ctrl_r0}"
WT="/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2"
M6B_SSH=(ssh -o HostKeyAlias=m6b.local -o BatchMode=yes 10.1.12.62)

if [[ -S "$SOCK" ]]; then
    python3 -c "
import sys; sys.path.insert(0, '$WT/research/v8_prefill/pipe/tp2')
import tp2_verify as tv
c = tv.Tp2Client('$SOCK', '$CTRL_SHM', timeout=5.0)
c.connect(); c.quit(); print('Clean QUIT RPC acknowledged')
" || true
    sleep 1
fi

if [[ -f /tmp/tp2_worker_logs/r0.pids ]]; then
    read hp wp < /tmp/tp2_worker_logs/r0.pids || true
    kill -TERM ${wp:-} ${hp:-} 2>/dev/null || true
    rm -f /tmp/tp2_worker_logs/r0.pids
fi

"${M6B_SSH[@]}" '
if [[ -f ~/tp2/worker/logs/r1.pids ]]; then
    read hp wp < ~/tp2/worker/logs/r1.pids || true
    kill -TERM ${wp:-} ${hp:-} 2>/dev/null || true
    rm -f ~/tp2/worker/logs/r1.pids
fi
' || true
rm -f "$SOCK"
echo "TP2 workers stopped."
