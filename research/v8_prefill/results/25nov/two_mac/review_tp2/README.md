# Claude's reproduction of Neon's Arch 3A v2 (super-adapter variant), m6b, 25 Nov 2026 20:38-20:40 PST

Code as Neon left it on m6b at 20:30 (uncommitted): `tp2_arch3a_v2.m` sha256 279d9033, `tp2_mix_v2.metal` df9d38bf,
binary b0726af0; `bench_baseline_sa_m6b.py` from Neon's worktree. Data: `m6b:~/tp2/arch3a_v2/data/sa` (Neon's export).
Run: `run_review1.sh` (8765 gate, m6b-ane lock as claude, replica stopped and restored, swap watchdog, journal
attempt/result lines, probe Core AI caches deleted). Raw log: `review1_m6b.log`; wrapper output: `run_review1.out`.

## Reproduced (two TP2 passes, baseline before and after)

| Item | Neon 20:26 | Claude pass 1 | Claude pass 2 |
|---|---:|---:|---:|
| Single-Mac served tree8 verify, 8K (64 layers + head) | 106.18 ms | 106.16 (before) | 106.22 (after) |
| same, 32K | 117.69 | 117.71 | 117.85 |
| same, 64K | 132.31 | 132.23 | 132.32 |
| TP2 4-layer x16, rank 1 (slower), tree8, 8K | 75.10 | 74.66 | 75.20 |
| same, 32K | 77.51 | 77.20 | 77.46 |
| same, 64K | 85.12 | 85.08 | 84.81 |
| same, 96K | 89.73 | 89.28 | 89.53 |
| TP2 64-layer state commit | 1.29 | 1.29 | 1.28 |
| VERIFY_REAL [sa] (p0=256 tree8, hybrid FFN, commit, p0=8192 KV) | PASS | PASS (identical values) | |

The baseline drifted under 0.2% across the window. One outlier: `FFN_PURE_ANE8K_R0_T8` ran at 741.7 us in pass 1
(p90 879) and 575.6 us in pass 2. It's the first ANE FFN run after the loads; the hybrid numbers used for the
projection were stable (578-588 us).

## Like-for-like verify (derived from the measured rows above)

TP2 = the rank 1 4-layer loop x 16, plus the unsplit head (4.22 ms) and the TP2 state commit (1.29 ms).
Single Mac = the served tree8 call (64 layers + head) plus its commit/accept (1.54 ms).

| Context | Single Mac | TP2 (estimate) | Ratio |
|---:|---:|---:|---:|
| 8K | 107.7 ms | 80.4 ms | 1.34x |
| 32K | 119.3 ms | 82.8 ms | 1.44x |
| 64K | 133.8 ms | 90.5 ms | 1.48x |

**Still not measured in the TP2 column:**
- The network exchange is a busy-wait of 23 us per sync (26 us for T=16), at `tp2_arch3a_v2.m:1151`. It has no
  real RDMA, no fp16 sum over the wire, and no waiting on the other Mac. The real mode (`--rdma-tp2`) exists in the
  code but hasn't been run.
- The TP2 runtime's own host work.
- The single-Mac baseline has no tree8 entry above 64K, so 96K isn't compared.

**Per cycle:** today's Pi session had about 19 ms of non-verify work per cycle (133.9 ms cycle, 115.0 ms
verify). If that stays the same, 32K would go from about 138 to about 102 ms per cycle, roughly 1.35x tok/s at
the same tokens per cycle.
