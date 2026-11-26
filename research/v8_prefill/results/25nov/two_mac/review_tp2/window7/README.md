# Window 7, 26 Nov 2026 03:27-03:31 PST: live two-Mac 64-layer TP2 (Neon's aad2480)

Command: `zsh review_tp2/run_window7.sh > review_tp2/run_window7.out` (my copy of Neon's `run_rdma_64l_2mac.sh` with
fixed m6b kill patterns, helper idle timeout 600 s, and a checked smoke). Source `aad2480`: engine sha `ba6b71c7`,
helper `6236e4e5`. Rank 0 on m6 (`rdma_en3`, `tp2_sa_4k_64l/tp0`), rank 1 on m6b (`rdma_en2`,
`~/tp2/model64_sa_4k/tp1`), helpers over POSIX shm, 30 iters, Lmax 98304, synthetic finite x reset every iteration.

| Context | T=8 total (p10 / p90) | 64L | head + argmax exchange | commit | Single Mac (tree8 + commit) | Ratio | T=16 total |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 77.10 ms (76.31 / 77.47) | 73.08 | 2.70 | 1.32 | 107.72 ms | 1.40x | 85.23 ms |
| 32K | 80.81 ms (80.35 / 81.09) | 76.77 | 2.70 | 1.31 | 119.23 ms | 1.48x | 93.46 ms |
| 64K | 87.48 ms (86.90 / 87.89) | 83.42 | 2.72 | 1.32 | 133.87 ms | 1.53x | 100.10 ms |
| 96K | 91.84 ms (91.28 / 93.23) | 87.83 | 2.71 | 1.31 | none | - | 107.25 ms |

- Both ranks agree to 0.06 ms (lockstep); nan=0 everywhere; rc0 = rc1 = 0 for both T.
- Cold load (aned compile) 85.9 s on m6, 85.7 s on m6b; rank 0 GPU load 15.8 s cold from SSD4TB. Rank 0 footprint
  5.77 GiB (T=8).
- Forge down 03:27:22-03:30:10 (restart via `subprocess.Popen(start_new_session=True)`), still listening 30 s later,
  smoke `291cfc5007e94fe6` PASS (`smoke.log`), replica ready 4.1 s, 18/18 `DELETE_CACHE rc=0` (`delete_cache.log`),
  journal attempt + result for 9 packages on each Mac (label `claude_tp2_64l`).
- Raw logs: `rank{0,1}_T{8,16}_*.log`, `helper_T*_*.log`, `rank0_T*_wd.log`, `../run_window7.out`.
