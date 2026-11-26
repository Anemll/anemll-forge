#!/bin/zsh
# Forge on 8765 with the dual-branch tree verify (25 Nov 2026, branch RDMA). Needs the verify replica on m6b (port 18766):
#   ssh -o HostKeyAlias=m6b.local 10.1.12.62 'nohup ~/pp2/start_replica.sh > ~/pp2/logs/dual_replica.out 2>&1 &'
# PP2 prefill is off here (m6b holds the replica instead of the PP2 stage). Rollback: stop this server, then (in
# anemll-forge-v8/research/v8_prefill/pipe) BUILD=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa
# GM=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa_w/manifest_best.json V8_SRV_DYLIB=libgpu_v8_f8q_uwlr.dylib
# DEC_DYLIB=libdec_gpu_tree_uw.dylib ./v8_server_dec8_qk.sh
cd /Users/anemll/Documents/Codex/ios-prefill-20261030/pp2srv && env PORT=8765 BUILD=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa GM=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa_w/manifest_best.json V8_SRV_DYLIB=libgpu_v8_f8q_uwlr.dylib DEC_DYLIB=libdec_gpu_tree_uw.dylib QKE=tg NGRAM_DRAFT=0 DRAFT_RING_SNAP=fix RUNG_SLICE=24,40,48,56 TREE=1 TREE_SAMPLED=1 DUAL_PEER=${DUAL_PEER:-10.1.12.62} DUAL_PORT=${DUAL_PORT:-18766} ./v8_server_tree_pp2.sh "$@"
