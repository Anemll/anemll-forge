#!/bin/zsh
# Claude's reproduction of Neon's arch3a_v2 (SA variant) + same-window single-Mac baseline on m6b, 25 Nov 2026.
# Code on m6b as Neon left it at 20:30: tp2_arch3a_v2.m sha 279d9033, tp2_mix_v2.metal df9d38bf, binary b0726af0.
S=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/25nov/two_mac/scripts
R=${0:A:h}
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=m6b.local 10.1.12.62)
$S/gate_8765.sh 0 || exit 2
$S/lock.sh acquire m6b-ane claude "review: reproduce arch3a_v2 SA + baseline" || exit 3
trap '$S/replica.sh start claude; $S/lock.sh release m6b-ane claude' EXIT
$S/replica.sh stop claude || exit 4
"${SSH[@]}" 'zsh -s' <<'REMOTE' > $R/review1_m6b.log 2>&1
cd ~/tp2/arch3a_v2
echo "=== Claude review run 1 on $(hostname) $(date -u +%FT%TZ) ==="
~/pp2/tools/swap_watchdog.sh $$ 1024 ~/tp2/logs/claude_review1_swap.log >/dev/null 2>&1 &
sleep 0.5; cat ~/tp2/logs/claude_review1_swap.log
PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python; J=~/pp2/tools/jrnl.py
B=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K
base() { env MODEL=$B/model SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 MLP_DS_DYN=0 V3_KV_IN=1 V3_PREFILL=0 \
  EMBED_NPY=$B/model/embed_tokens_fp16.npy RUNTIME=coreai MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 TREE=1 TREE_SAMPLED=1 \
  RUNG_SLICE=24,40,48,56 $PY bench_baseline_sa_m6b.py --iters 15 --warmup 3 2>&1 | grep -E "^SINGLE_SA|LOADED"; }
BP=(~/pp2/build_sa/chunk_L*.aimodel ~/pp2/head/head_T8.aimodel)
BA=($($PY $J attempt claude_review_baseline "${BP[@]}"))
echo "=== BASELINE run A (before TP2) ==="; base
PK=(data/sa/tp0_ffn6k_sa_L00-03.aimodel data/sa/tp1_ffn6k_sa_L00-03.aimodel data/sa/tp0_ffn8k_sa_L00-03.aimodel)
TA=($(JRNL_PY=$PWD/tp2_arch3a_v2 $PY $J attempt claude_review_tp2 "${PK[@]}"))
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 CAI_DYLIB=~/tp2_mlp/src/build/libcoreai_bridge.dylib
echo "=== TP2 verify-real sa ==="; ./tp2_arch3a_v2 --verify-real tp2_mix_v2.metal data/sa sa 2>&1 | grep -v -E "Warning: no minimum"
echo "=== TP2 bench-single sa, pass 1 ==="; ./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal data/sa sa 60 2>&1 | grep -v -E "Warning: no minimum"
echo "=== TP2 bench-single sa, pass 2 ==="; ./tp2_arch3a_v2 --bench-single tp2_mix_v2.metal data/sa sa 60 2>&1 | grep -v -E "Warning: no minimum"
echo "=== BASELINE run B (after TP2) ==="; base
i=1; for p in "${BP[@]}"; do $PY $J result claude_review_baseline ok ${BA[$i]} $p; i=$((i+1)); done
i=1; for p in "${PK[@]}"; do JRNL_PY=$PWD/tp2_arch3a_v2 $PY $J result claude_review_tp2 ok ${TA[$i]} $p; i=$((i+1)); done
echo "=== cleanup: delete the TP2 probe caches (same executable) ==="
for p in "${PK[@]}"; do ./tp2_arch3a_v2 --delete-cache ~/tp2/arch3a_4l/libcoreai_del.dylib $PWD/$p 2>&1 | grep DELETE_CACHE; done
cat ~/tp2/logs/claude_review1_swap.log; df -h / | tail -1
REMOTE
echo "remote exit $?"
