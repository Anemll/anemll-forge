#!/bin/zsh
# gate_8765.sh [idle_min=5]: exit 0 only when forge on 8765 may be stopped or benchmarked (Pi idle). Run on m6.
#   - no request in flight (the server log's last "request:" line has its completion line)
#   - 0 ESTABLISHED client connections to 127.0.0.1:8765
#   - the last request started more than idle_min minutes ago (idle_min 0: skip this check)
#   - the reviewer's window (22nov_review runner.lock) is not running
# Exit 2 = not safe (prints why). Hold the 8765 lock (lock.sh) before stopping forge, re-run this gate right before the stop.
IDLE=${1:-5}
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
bad=0
l=$(grep -E '^\[[0-9:]{8}\] (request:|prompt [0-9]+ \(cached)' $SLOG | tail -1)
[[ "$l" == *request:* ]] && { echo "NOT SAFE: request in flight: ${l:0:100}"; bad=1; }
m=$(lsof -nP -iTCP:8765 -sTCP:ESTABLISHED 2>/dev/null | awk 'NR>1' | wc -l | tr -d ' ')
(( m > 0 )) && { echo "NOT SAFE: $m established socket(s) on 8765"; bad=1; }
if (( IDLE > 0 )); then
  r=$(grep -E '^\[[0-9:]{8}\] request:' $SLOG | tail -1 | cut -c2-9)
  if [[ -n $r ]]; then
    now=$(date +%s); t=$(date -j -f "%Y-%m-%d %H:%M:%S" "$(date +%Y-%m-%d) $r" +%s); (( t > now )) && t=$(( t - 86400 ))
    age=$(( (now - t) / 60 )); (( age < IDLE )) && { echo "NOT SAFE: last request started $age min ago (< $IDLE)"; bad=1; }
  fi
fi
lsof /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/22nov_review/windows/runner.lock >/dev/null 2>&1 \
  && { echo "NOT SAFE: the reviewer's window holds runner.lock"; bad=1; }
(( bad )) && exit 2
echo "gate ok (idle >= $IDLE min, no request in flight, no connections)"; exit 0
