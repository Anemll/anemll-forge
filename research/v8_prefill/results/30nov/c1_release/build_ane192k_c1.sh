#!/bin/zsh
# 30 Nov 2026: ANE-only Forge C1 for the main branch. The release 0.2.1 192K recipe (v02_mixed_build.sh, 19 Oct:
# kv8, ladder 8K-192K with a 96K entry, 64-row prefill up to 96K and 32-row above, verify tiles 2048 up to 128K and
# 4096 at 192K, 8-bit attention), with the C1 export (release 0.2 codes, LUTs and scales; super-adapter fused into
# the fp16 low-rank factors: attention rank 64, MLP rank 32). Builder from branch c1-ane (= origin/main 703131e).
# Output on the SSD; no ANE compile here (tests use a capped build: forge.py compile --ctx 16K).
# Swap watchdog (+1024 MB) on the builder; stops if the internal disk drops under 15 GiB.
set -u
R=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/results/30nov/c1_release
CODE=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-c1main
BPY=/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python
WD=/Users/anemll/Models/vq27b/tools/swap_watchdog.sh
EXP=/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_c1
OUTD=/Volumes/SSD4TB/anemll-forge-research/coreai_c1_m6_192k
LADDER=8192,16384,32768,65536,98304,131072,196608
L=$R/build_ane192k_c1.log
say() { echo "$(date '+%F %T') $*" | tee -a $L; }
free=$(df -g / | awk 'NR==2 {print $4}')
say "start: code $(git -C $CODE rev-parse --short HEAD) export $EXP out $OUTD internal free ${free} GiB"
(( free >= 18 )) || { say "internal disk under 18 GiB: not starting"; exit 1; }
cd $CODE
MODEL=/Volumes/SSD4TB/Qwen3.8-27B EXPORT_DIR=$EXP OUT=$OUTD \
SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 QCONV_INT8=0 ATT_S8_UNIT=0.25 ATT_S8B_UNIT=0.25 \
ATT_INT8MM=s8,s8b,sm8,pvf8 KV_KEYS_T=1 TPS=64 TPS_LONG=32 PREFILL_LONG_FROM=98304 \
ATT_BLOCK_PREFILL=4096 ATT_BLOCK_PREFILL_LONG=8192 ATT_BLOCK_LONG=4096 ATT_LONG_FROM=131072 \
  nice -n 5 $BPY coreai/qwen38_coreai_build.py all --kv-cache-dtype kv8 --ctx $LADDER --pctx $LADDER \
  >> $R/builder.log 2>&1 &
BP=$!
$WD $BP 1024 $R/build.watchdog > /dev/null 2>&1 &
W=$!
say "builder pid $BP, watchdog pid $W"
wait $BP; rc=$?
kill $W 2>/dev/null
say "build rc $rc; internal free $(df -g / | awk 'NR==2 {print $4}') GiB; out $(du -sh $OUTD 2>/dev/null | cut -f1)"
exit $rc
