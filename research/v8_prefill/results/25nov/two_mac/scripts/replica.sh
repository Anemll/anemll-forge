#!/bin/zsh
# replica.sh stop|start|status <owner>: the dual-tree verify replica on m6b (port 18766). Run on m6.
#   stop   needs YOU to hold the m6b-ane lock (lock.sh acquire m6b-ane <owner> ...) and no 8765 request in flight
#          (a stop between requests; forge then decodes on m6 alone, same outputs, and retries the replica every 60 s)
#   start  journals the replica's Core AI loads (m6b:~/pp2/tools/jrnl.py), starts ~/pp2/start_replica.sh, waits for
#          "ready"; release the m6b-ane lock after this. forge reconnects by itself within 60 s (full state sync).
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
S=${0:A:h}; cmd=$1; owner=$2
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
holder() { "${SSH[@]}" "cat /Users/anemll/pp2/locks/ane.lock/owner 2>/dev/null"; }
case $cmd in
  stop)
    [[ "$(holder)" == "$owner |"* ]] || { echo "refused: hold the m6b-ane lock first ($($S/lock.sh status | head -1))"; exit 4; }
    l=$(grep -E '^\[[0-9:]{8}\] (request:|prompt [0-9]+ \(cached)' /Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log | tail -1)
    [[ "$l" == *request:* ]] && { echo "refused: an 8765 request is in flight; retry between requests"; exit 2; }
    "${SSH[@]}" 'pkill -TERM -f dual_replica.py; for i in {1..30}; do pgrep -f dual_replica.py >/dev/null || break; sleep 1; done; pgrep -fl dual_replica.py || echo "replica stopped"' ;;
  start)
    "${SSH[@]}" "pgrep -f dual_replica.py >/dev/null && { echo 'already running'; exit 0; }
      cd ~/pp2/tools && ids=(\$($PY jrnl.py attempt dual_replica ~/pp2/build_sa/chunk_L*.aimodel))
      (nohup ~/pp2/start_replica.sh > ~/pp2/logs/dual_replica.out 2>&1 &)
      ok=failed; for i in {1..240}; do grep -q '\"ready\"' ~/pp2/logs/dual_replica.out && { ok=ok; break; }; pgrep -f dual_replica.py >/dev/null || break; sleep 1; done
      i=1; for p in ~/pp2/build_sa/chunk_L*.aimodel; do $PY jrnl.py result dual_replica \$ok \${ids[\$i]} \$p; i=\$((i+1)); done
      echo \"replica start: \$ok\"; grep '\"ready\"' ~/pp2/logs/dual_replica.out | tail -1" ;;
  status|"")
    "${SSH[@]}" 'pgrep -fl dual_replica.py | cut -c1-80 || echo "replica not running"; tail -3 ~/pp2/logs/dual_replica.jsonl | cut -c1-160'
    $S/lock.sh status | head -1 ;;
  *) echo "usage: replica.sh stop|start|status <owner>"; exit 1 ;;
esac
