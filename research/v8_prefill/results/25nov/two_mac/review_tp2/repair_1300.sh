#!/bin/zsh
# 26 Nov 2026 13:00: repair 8765 after window 15. At 12:37:27 (w15's cold compile of 8 PF768 packages) aned deleted the
# model.hwx of the served v8_dec8ts_sa/chunk_L32-39.aimodel while its Core AI entry stayed: every load = nilError.
# Delete that one entry (coreai_cache_delete.py, the served python), recompile with the journaled forge.py compile (only
# L32-39 is missing, the rest load from cache), check every ANE program the served build and its GPU tables reference,
# then restart the served TP2 build (tp2srv) and smoke it (56bff81f2fcd1d89). Runs as Neon's restore delegate under the
# 8765 lock Neon holds ("restore C/tp2srv after w15"); forge is already down.
set -u
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
V=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill
R=${0:A:h}; O=$R/repair_1300; mkdir -p $O
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
FORGE=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge
TP2S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/scripts
SLOG=/Volumes/SSD4TB/anemll-forge-research/coreai_seg_logs/v8_server.log
B=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa
GM=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa_w/manifest_best.json
C=/Users/anemll/Documents/Codex/ios-prefill-20261030; D=$C/tp2srv/tp2; DO=$C/tp2osrv/tp2
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
say() { echo "$(date +%T) $*"; }
check_hwx() {   # every ANE program of the served build, head and drafter + every HWX the served GPU tables reference
  (cd $TP2S && $PY - "$B" "$GM" <<'PYEOF' 2>&1 | grep -v Warning
import glob, json, os, re, sys
from pathlib import Path
sys.path.insert(0, ".")
import m6_hwx_inspect as m
b, gm = sys.argv[1:3]
man = json.load(open(f"{b}/manifest.json"))
head = man["head"]["file"]; head = head if os.path.isabs(head) else f"{b}/{head}"
pk = sorted(glob.glob(f"{b}/*.aimodel")) + [head, "/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/drafter/all3/dflash2_lut4_gptq_nohead.aimodel"]
bad = 0
for p in pk:
    h = m.hwx_paths(Path(p)); ok = bool(h) and all(x.exists() for x in h); bad += not ok
    print(f"  {os.path.basename(p):36s} {'present' if ok else 'MISSING'}")
ref = sorted(set(re.findall(r'"(/[^"]*model\.hwx)"', open(gm).read())))
miss = [x for x in ref if not os.path.exists(x)]
print(f"  served GPU tables: {len(ref)} HWX referenced, {len(miss)} missing")
sys.exit(1 if bad or miss else 0)
PYEOF
  )
}
start_forge() {
  $PY -c "import subprocess; f=open('$O/launcher_served.out','wb'); subprocess.Popen(['./start_tp2.sh'], cwd='$C/tp2srv', stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)"
  for i in {1..120}; do lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 2; done; sleep 30
  local np=$(lsof -nP -t -iTCP:8765 -sTCP:LISTEN | head -1); say "forge pid ${np:-NONE} (served, 30 s after listen)"
  [ -n "$np" ] && grep -qE 'tp2: connected|tp2: BANNER.*connected=True' $SLOG; }

lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 && { say "8765 is up: nothing to repair here"; exit 4; }
pgrep -f 'forge.py compile' >/dev/null && { say "a forge.py compile is running: stop"; exit 4; }
say "disk $(df -h /System/Volumes/Data | awk 'NR==2{print $4}') free | swap $(sysctl -n vm.swapusage)"
say "=== 1. HWX before ==="; check_hwx
say "=== 2. delete the Core AI entry of chunk_L32-39 (served python) ==="
$PY $FORGE/scripts/coreai_cache_delete.py --delete $B/chunk_L32-39.aimodel > $O/delete.log 2>&1 || { say "delete failed: $(tail -3 $O/delete.log)"; exit 1; }
grep -v Warning $O/delete.log | tail -3
say "=== 3. journaled forge.py compile of v8_dec8ts_sa (mode 2) ==="
SW0=$(sysctl -n vm.swapusage | awk '{print $6}' | tr -d M)
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 $PY $V/v8/journal_compile.py $B > $O/compile.log 2>&1 &
CP=$!
while kill -0 $CP 2>/dev/null; do   # swap guard on the compile only (+1024 MB): kill forge.py's child
  sw=$(sysctl -n vm.swapusage | awk '{print $6}' | tr -d M)
  if (( ${sw%.*} - ${SW0%.*} > 1024 )); then say "swap +1 GB: stopping the compile"; pkill -TERM -P $(pgrep -f 'forge.py compile' | head -1); fi
  sleep 5
done
wait $CP; rc=$?
say "compile rc=$rc: $(grep -E 'done in|compiled|error' $O/compile.log | tail -2 | cut -c1-160)"
(( rc == 0 )) || exit 1
say "=== 4. HWX after ==="; check_hwx || { say "programs still missing: stop"; exit 1; }
say "=== 5. restart the served TP2 build (tp2srv) ==="
$DO/stop_workers.sh >/dev/null 2>&1; $D/stop_workers.sh > $O/stop_workers.log 2>&1
$D/start_workers.sh > $O/start_workers.log 2>&1 || { say "served workers failed: $(tail -3 $O/start_workers.log)"; exit 1; }
start_forge || { say "served forge did not come up / connect: $(tail -3 $SLOG | cut -c1-200)"; exit 1; }
$S/gate_8765.sh 0 >/dev/null || { say "Pi already active: skipping the smoke"; exit 0; }
(cd $V && $PY bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label repair_smoke \
  --out $O/smoke.json --log $SLOG --idle-s 5) > $O/smoke.log 2>&1
c=$(grep -o 'output checksum [0-9a-f]*' $O/smoke.log | awk '{print $3}')
grep -E 'tok/s' $O/smoke.log | cut -c1-200
[ "$c" = 56bff81f2fcd1d89 ] && say "smoke PASS ($c)" || say "smoke: checksum ${c:-none} (reference 56bff81f2fcd1d89)"
grep -E 'tp2: [0-9]+ cycles' $SLOG | tail -1 | cut -c1-200
say "disk $(df -h /System/Volumes/Data | awk 'NR==2{print $4}') free | swap $(sysctl -n vm.swapusage)"
