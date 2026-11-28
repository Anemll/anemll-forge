#!/bin/zsh
# 28 Nov 2026: stage the served two-Mac TP2 build (C1 + Job B, r20c + 28 Nov drafter) for a private HF repo.
# Copies resolve symlinks (-L), skip the shared 2.4 GB embedding (it lives in the public 192K repo) and AppleDouble files,
# and run at background I/O priority so the served 8765 is not disturbed.
set -u
ST=/Volumes/SSD4TB/anemll-forge-research/hf_stage_tp2_c1
SSHC="ssh -o BatchMode=yes -o HostKeyAlias=m6b.local"
say() { echo "$(date +%T) $*"; }
RS=(taskpolicy -b rsync -rLt --exclude embed_tokens_fp16.npy --exclude '._*' --exclude .DS_Store)
say "rank0";    $RS /Users/anemll/tp2deploy/model64_c1_gpu8k/tp0/ $ST/rank0/ || exit 1
say "drafter0"; $RS /Users/anemll/tp2deploy/drafter_tp2_bal/tp0/ $ST/drafter_tp2/rank0/ || exit 1
say "head";     $RS /Volumes/SSD4TB/anemll-forge-research/coreai_seg2/release_vq3pA_mixh_s600_k1_mat_kv8/head_T8.aimodel $ST/host/ || exit 1
say "drafter pkg"; $RS /Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/drafter/c1_jobB_gptq/ $ST/host/drafter_c1_jobB_gptq/ || exit 1
say "rank1 (from m6b)";    $RS -e "$SSHC" --rsync-path='nice -n 19 rsync' 10.1.12.62:tp2/model64_c1_gpu8k/tp1/ $ST/rank1/ || exit 1
say "drafter1 (from m6b)"; $RS -e "$SSHC" --rsync-path='nice -n 19 rsync' 10.1.12.62:tp2/drafter_tp2_bal/tp1/ $ST/drafter_tp2/rank1/ || exit 1
say "done"; du -sh $ST/rank0 $ST/rank1 $ST/drafter_tp2/* $ST/host/* ; df -h /Volumes/SSD4TB /System/Volumes/Data | awk '{print $4, $9}'
