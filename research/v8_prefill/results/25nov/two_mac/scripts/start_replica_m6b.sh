#!/bin/zsh
# Dual-branch tree verify replica (25 Nov 2026, branch RDMA): the served target on m6b, port 18766.
B=/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K
cd /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-v8/research/v8_prefill/pipe/dual
exec env MODEL=$B/model SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 MLP_DS_DYN=0 V3_KV_IN=1 V3_PREFILL=0 \
  EMBED_NPY=$B/model/embed_tokens_fp16.npy RUNTIME=coreai MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 TREE=1 TREE_SAMPLED=1 \
  RUNG_SLICE=24,40,48,56 /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python dual_replica.py \
  --dual-port 18766 --dual-log /Users/anemll/pp2/logs/dual_replica.jsonl --hf $B/model --model-dir /Users/anemll/pp2/build_sa \
  --ctx 98304 --host 127.0.0.1 --port 8799 --runtime coreai --kv-cache-dtype auto --plain
