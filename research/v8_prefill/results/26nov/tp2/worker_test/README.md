# Persistent 64L TP2 Verifier Daemon, Server Shim & Full 253-Position KL/FP32 Audit (26 Nov 2026, branch `RDMA-tp2`)

All tests ran 100% on `m6b` under `$S/lock.sh acquire m6b-ane neon` + `$S/replica.sh stop/start` (zero `m6:8765` touch, `0 MB` swap delta, all 18 `tp2_worker` Core AI caches journaled and deleted `rc=0 ok`, `dual_replica` restored in `2.4 s`).

- **Code:** `research/v8_prefill/pipe/tp2/{tp2_ipc.h,tp2_rdma_helper.c,tp2_worker.m,tp2_verify.py,start_tp2_workers.sh,stop_tp2_workers.sh,test_tp2_worker.py,verify_lut4_fp32.py,verify_kl_253_m6b.py,run_test_worker_m6b.sh,tp2_engine_64l.m,run_rdma_64l_2mac.sh}` and 4-line `TP2_VERIFY=1` hook in `research/v8_prefill/pipe/v8_server.py`.
- **Raw logs:** `results/26nov/tp2/worker_test/{m6b_worker_test.log,delete_cache.log}`.
- **Exact command:** `zsh research/v8_prefill/pipe/tp2/run_test_worker_m6b.sh`.

## 1. FP32 PyTorch Reference Verification of `L24..L63` Scalar LUT4 (`lut4_mmT_lr`)
Verified `L24` (GDN), `L27` (Attn), `L40` (GDN), and `L63` (Attn) directly against exact FP32 PyTorch dequantized `release_vq3pA_sa_p64` weights (tree-masked `T=8`):

| Layer | Type | Format | Rel L2 | Cosine | Max Abs | Status |
|---|---|---|---:|---:|---:|---|
| `L24` | GDN | `LUT4` (`lut4_mmT_lr`) | `0.00042` | `1.000000` | `0.0024` | PASS |
| `L27` | Attn | `LUT4` + INT8 KV | `0.00683` | `0.999977` | `0.0385` | PASS |
| `L40` | GDN | `LUT4` (`lut4_mmT_lr`) | `0.00043` | `1.000000` | `0.0018` | PASS |
| `L63` | Attn | `LUT4` + INT8 KV | `0.00862` | `0.999963` | `0.1220` | PASS |

This rules out any kernel bug in `lut4_mmT_lr` on `L24..L63`.

## 2. Full 253-Position KL, Top-1/Top-5, Logit Cosine & DFlash2 Tap Cosine Audit (Claude 03:40 #4)
Compared all 253 teacher-forced positions across the 4 `smoke_2k_v1.json` tasks between **TP2 64L** (`tp2_worker` full `248,320`-vocab logits & taps), **served `build_sa`** (`CoreAIQwenBridge` on `m6b`, `~/pp2/build_sa`), and the **live `m6:8765`** greedy reference (`V8Prefill` + `build_sa`):

| Metric (all 253 positions) | Result |
|---|---|
| Served `build_sa` vs live `8765` top-1 agreement | `247 / 253 (97.63%)` |
| **TP2 64L vs live `8765` top-1 agreement** | **`248 / 253 (98.02%)`** |
| TP2 64L vs served `build_sa` top-1 agreement | `246 / 253 (97.23%)` |
| **TP2 64L vs served `build_sa` top-5 agreement** | **`253 / 253 (100.00%)`** |
| **`KL(served || TP2)`** | median **`0.00003`**, mean `0.00875`, p90 `0.01515`, p99 `0.19498`, max `0.32833` |
| **`KL(TP2 || served)`** | median **`0.00003`**, mean `0.00839`, p90 `0.01413`, p99 `0.20026`, max `0.31602` |
| **Logit cosine (248,320 dims)** | median **`0.998689`**, mean `0.996176`, min `0.918290` |
| **DFlash2 tap cosine (25,600 dims)** | median **`0.996553`**, mean `0.990023`, min `0.685710` |

Note: At 4 of the 7 positions where TP2 differs from `build_sa` (`c1@0`, `c1@54`, `c3@0`, `c3@16`), **TP2 matches live `8765`** (`V8Prefill` + `build_sa`), because both V8 prefill and TP2 execute FP32 GPU DeltaNet recurrence and FP32 softmax rather than ANE FP16 DeltaNet + FP8 softmax.

## 3. Persistent `tp2_worker` Daemon + `Tp2Client` + State Handover Verification (5/5 PASS)
Both real `tp2_worker` daemons (Rank 0 + Rank 1, `Lmax=4096`) ran over `tp2_rdma_helper` (`tcp` loopback) on 24 GB `m6b` (`phys_footprint = 3.79 GiB` each, `0 MB` swap delta, cached load `0.40s` / `0.55s` ANE):

1. `commit_pending_gdn_np` (`pending = 0, 1, 4, 8`) vs float64 reference: **PASS**.
2. `PING` / `RESET` / zero-copy control SHM + localhost Unix socket: **PASS**.
3. Teacher-forced 64L parity across all 4 cases (`253` positions) with `want_logits=True` (exact full `248,320`-vocab fp16 gather for sampled `temp > 0`): **`248 / 253 (98.02%)`**, `argmax(full_logits) == RDMA argmax` on **`253 / 253`**, taps finite & verified on all 253 positions.
4. Bidirectional state handover (`PULL_STATE` -> segmented `MockBridge` -> `RESET(scrub_kv=True)` -> `PUSH_STATE` -> resume): **`16 / 16` exact tokens** (`pull = 50.2 ms GDN + 2.8 ms KV`, `push = 26.1 ms GDN + 1.4 ms KV`).
5. Branched tree `[0, 1, 6, 7]` (with decoys at `[2,3,4,5]`) vs equivalent linear chain: **`4 / 4` path argmax + post-commit next-token argmax exact match**, DFlash2 taps `rel = 0.001292`, `cos = 0.999999`.
