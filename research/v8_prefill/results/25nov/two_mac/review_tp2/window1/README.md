# First live two-Mac TP2 run (Arch 3A, 4 layers, real RDMA), 25 Nov 2026 21:19-21:21 PST

Code: Neon's `RDMA-tp2` `a2b24a5` (`tp2_arch3a_v2.m` sha 70931ad6), built fresh on both Macs. Data `sa_4k`
(the super-adapter export with a 4K+4K / 5K+4K ANE+GPU FFN split). Rank 0 ran on m6 (`rdma_en3`), rank 1 on m6b
(`rdma_en2`), 80 iterations.
Run: `../run_window1.sh`. Forge on 8765 was stopped 21:19:02 - 21:21:11 under the gate and both locks, and the
replica was stopped too.
- Hygiene: watchdog on the rank 0 pid; Core AI loads journaled on both Macs (`jr_m6.py`, `jrnl.py`); all 4 probe
  caches deleted (rc=0).
- Restored: forge pid 66812 with its watchdog, smoke checksum 291cfc5007e94fe6 unchanged, 0 mismatches.
- Raw logs: `rank0_T8_m6.log`, `rank1_T8_m6b.log`, `rank1_T16_m6b.log`, `rank0_T16_m6.log`, `*_wd.log`.

## T=8: parity PASS, but much slower than the simulated network

`L3 after_layer rel=0.00169 cos=0.999999` on both ranks, through the real RDMA all-reduce.

| Context | Live 64L (4L x16) | Simulated Run 2 (rank 1) | Extra | Rank 0 ar1 / ar2 (us) | Rank 1 ar1 / ar2 (us) |
|---:|---:|---:|---:|---:|---:|
| 8K | 112.59 ms | 70.03 ms | +42.6 ms | 125.7 / 464.6 | 51.0 / 37.5 |
| 32K | 117.06 | 72.42 | +44.6 | 57.6 / 159.0 | 56.6 / 37.4 |
| 64K | 121.11 | 80.61 | +40.5 | 62.6 / 205.0 | 51.7 / 37.4 |
| 96K | 126.51 | 84.38 | +42.1 | 53.6 / 126.1 | 68.2 / 37.5 |

- **The extra time is constant:** about 42 ms per 64 layers, or 660 us per layer, at every context. So it is a
  per-layer cost, not attention.
- **The exchange explains only part of it.** The simulation assumed 46 us per layer. Rank 0 measured 180-590 us
  for its two exchanges, which includes waiting for rank 1. Rank 0 waits mostly after the FFN (ar2), so rank 1's
  5K+4K FFN is the slower side.
- **About 450 us per layer is still unexplained at 32K-96K.** The live loop's CPU steps (`add3AndPackANE`,
  `sumAneAndGpuFFN`, the residual add) and m6 itself have never been timed on their own. All earlier benches ran on
  m6b only.

**Like-for-like verify** (adding head 4.22 ms and commit 1.29 ms; single Mac = `build_sa` tree8 + commit, measured
on m6b at 20:38):

| Context | Single Mac | Live TP2 | Ratio |
|---:|---:|---:|---:|
| 8K | 107.7 ms | 118.1 ms | 0.91x |
| 32K | 119.3 | 122.6 | 0.97x |
| 64K | 133.8 | 126.6 | 1.06x |

## T=16: not run

Rank 1 failed at load: `no function 'ffn_L0_T16' in .../sa_4k/tp1_ffn6k_sa_4k_L00-03.aimodel (have ffn_L0..3_T8)`.
Rank 0 then failed to connect (`tcp connect 10.1.12.62:18626 failed`) after retrying for about 100 s.
