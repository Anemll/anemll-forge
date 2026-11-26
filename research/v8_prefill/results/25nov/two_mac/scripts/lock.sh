#!/bin/zsh
# Shared resource locks for the two-Mac work (25 Nov 2026). Run on m6.
#   lock.sh acquire <m6b-ane|8765> <owner> "<purpose>"   exit 0 = yours, 3 = held (prints the holder and age)
#   lock.sh release <m6b-ane|8765> <owner>               only the holder releases; exit 4 if you are not the holder
#   lock.sh status
# A lock is a directory (mkdir is atomic) with an "owner" file: "<owner> | <purpose> | <epoch> | <iso time>".
#   m6b-ane  m6b:/Users/anemll/pp2/locks/ane.lock    exclusive use of m6b's ANE / GPU / memory, incl. stopping the dual replica
#   8765     m6:/Users/anemll/Documents/Codex/ios-prefill-20261030/pp2srv/locks/8765.lock   stopping / restarting / benchmarking forge on 8765
# No automatic stealing: a stale lock is reported; ask its owner in HANDOFF.md or Anemll before removing it.
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
L8765=/Users/anemll/Documents/Codex/ios-prefill-20261030/pp2srv/locks/8765.lock
LANE=/Users/anemll/pp2/locks/ane.lock
run() { if [[ $1 == m6b-ane ]]; then "${SSH[@]}" "$2"; else zsh -c "$2"; fi }
dir() { [[ $1 == m6b-ane ]] && echo $LANE || echo $L8765; }
show() { local d=$(dir $1); local o=$(run $1 "cat $d/owner 2>/dev/null"); if [[ -z "$o" ]]; then echo "$1: free"; else
  local t=$(echo "$o" | awk -F' [|] ' '{print $3}'); echo "$1: HELD by $o (age $(( ($(date +%s) - t) / 60 )) min)"; fi }
cmd=$1; name=$2; owner=$3; purpose=$4
case $cmd in
  acquire)
    [[ $name == (m6b-ane|8765) && -n $owner ]] || { echo "usage: lock.sh acquire <m6b-ane|8765> <owner> \"<purpose>\""; exit 1; }
    d=$(dir $name)
    line="$owner | $purpose | $(date +%s) | $(date -u +%FT%TZ)"
    if run $name "mkdir -p $(dirname $d) && mkdir $d 2>/dev/null && printf '%s\n' ${(qq)line} > $d/owner"; then
      echo "$name: acquired by $owner"; exit 0; fi
    show $name; exit 3 ;;
  release)
    d=$(dir $name); o=$(run $name "cat $d/owner 2>/dev/null")
    [[ -z "$o" ]] && { echo "$name: not held"; exit 0; }
    [[ "$o" == "$owner |"* ]] || { echo "$name: held by someone else: $o"; exit 4; }
    run $name "rm -rf $d" && echo "$name: released by $owner" ;;
  status|"")
    show m6b-ane; show 8765
    lsof /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/22nov_review/windows/runner.lock >/dev/null 2>&1 \
      && echo "reviewer window (22nov_review runner.lock): HELD" || echo "reviewer window (22nov_review runner.lock): free" ;;
  *) echo "usage: lock.sh acquire|release|status ..."; exit 1 ;;
esac
