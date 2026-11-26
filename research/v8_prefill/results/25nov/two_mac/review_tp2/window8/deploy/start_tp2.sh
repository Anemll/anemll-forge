#!/bin/zsh
# Forge on 8765 with the two-Mac TP2 verifier (26 Nov 2026; Neon's 3328ab1 shim, pinned in tp2srv/tp2). Needs the
# workers running (tp2/start_workers.sh). Same env as pp2srv/start_dual.sh without DUAL_PEER, plus TP2_VERIFY=1.
# Rollback: stop this server, tp2/stop_workers.sh, then pp2srv/start_dual.sh and the replica.
cd /Users/anemll/Documents/Codex/ios-prefill-20261030/tp2srv && env PORT=8765 BUILD=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa GM=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa_w/manifest_best.json V8_SRV_DYLIB=libgpu_v8_f8q_uwlr.dylib DEC_DYLIB=libdec_gpu_tree_uw.dylib QKE=tg NGRAM_DRAFT=0 DRAFT_RING_SNAP=fix RUNG_SLICE=24,40,48,56 TREE=1 TREE_SAMPLED=1 TP2_VERIFY=1 TP2_SOCK=/tmp/tp2srv_r0.sock TP2_CTRL_SHM=/tp2srv_ctrl_r0 ./v8_server_tree_pp2.sh "$@"
