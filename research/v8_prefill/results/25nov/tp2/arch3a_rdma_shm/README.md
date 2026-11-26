# Live Two-Mac Arch 3A TP2 RDMA AllReduce via Zero-Copy SHM Helper (26 Nov 2026, branch `RDMA-tp2`)

Closes Blocking Finding #1 (real two-Mac RDMA AllReduce) and Claude's 22:10 PST `DIAGNOSIS.md` asks (separate RDMA+TCP helper process keeping all Thunderbolt sockets out of the compute process, finite `x` reset each iteration, per-stage timers, Rank 1 `T=16` package, and all 5 wrapper fixes).

- **Hardware:** `m6` (32 GB, `rdma_en3`, Rank 0: `4K ANE + 4K GPU`) <-> `m6b` (24 GB, `rdma_en2`, Rank 1: `5K ANE + 4K GPU`), real Qwen3.8-27B V8 + Super-Adapter (`release_vq3pA_sa_p64`, `sa_4k`), branched `tree8` (`T=8`) and `T=16`.
- **Code:** `research/v8_prefill/pipe/tp2/{tp2_rdma_helper.c,tp2_arch3a_v2.m,tp2_mix_v2.metal,export_tp1_t16_only.py,run_rdma_2mac.sh}` (commit `583bb9c`).
- **Raw logs:** `rank0_T8_m6.log`, `rank1_T8_m6b.log`, `rank0_T16_m6.log`, `rank1_T16_m6b.log`, `helper_T*_*.log`, `rank0_T*_wd.log`, `forge_launcher.out`.
- **Command:** `zsh research/v8_prefill/pipe/tp2/run_rdma_2mac.sh`
- **Hygiene:** Passed `$S/gate_8765.sh 5` twice, held both `8765` and `m6b-ane` locks, armed `swap_watchdog.sh` on binary PIDs, journaled Core AI loads on both Macs (`jr_m6.py` + `jrnl.py`), deleted probe caches on both Macs (`DELETE_CACHE -> rc=0 ok`), restored forge (`pid 32845`) + `watchdog_v8_server.log` and `dual_replica` (`load_s: 2.4 s`), and released both locks.

## Key Live Two-Mac Results

### 1. Live Two-Mac Real-State Branched `tree8` Parity (`T=8`, `p0=256`): PASS
- `LIVE_2MAC_SHM L3 after_layer` (both Rank 0 on `m6` and Rank 1 on `m6b`): **`rel=0.00169`, `cos=0.999999`, `max_abs=0.0530` [PASS]**, `nan=0` across all 4 contexts and both `T=8` and `T=16`.

### 2. Moving TB4 Sockets into `tp2_rdma_helper` Recovers the Full `-40 to -44 ms`
Zero-copy POSIX shared memory (`newBufferWithBytesNoCopy` on `shm->send_buf` + `ibv_reg_mr` on `shm->send_buf`/`shm->recv_buf` inside `tp2_rdma_helper`) keeps zero Thunderbolt sockets in the compute process and delivers `19.0-22.6 us` per 80 KB exchange (`36.4-44.7 us` per 160 KB `T=16` exchange):

| `sa_4k` 4L x 16 = 64L projected (`iters=80`) | Window 1 (TB socket in proc) | Simulated single-Mac (`a2b24a5`) | **Live 2-Mac RDMA SHM (`T=8`, projected 64L)** | Delta vs sim | **Live 2-Mac RDMA SHM (`T=16`, `2x` tree width, projected 64L)** |
|---:|---:|---:|---:|---:|---:|
| `8K` | `112.59 ms` | `70.03 ms` | **`70.10 ms`** (`p10 68.8 / p90 71.5`) | `+0.07 ms` | **`77.65 ms`** (`p10 76.5 / p90 78.4`) |
| `32K` | `117.06 ms` | `72.42 ms` | **`72.89 ms`** (`p10 72.5 / p90 73.6`) | `+0.47 ms` | **`84.72 ms`** (`p10 84.1 / p90 86.5`) |
| `64K` | `121.11 ms` | `80.61 ms` | **`80.84 ms`** (`p10 79.7 / p90 81.4`) | `+0.23 ms` | **`92.25 ms`** (`p10 91.2 / p90 93.2`) |
| `96K` | `126.51 ms` | `84.38 ms` | **`85.21 ms`** (`p10 84.6 / p90 86.0`) | `+0.83 ms` | **`99.57 ms`** (`p10 98.4 / p90 100.6`) |

Per-layer stage breakdown (`T=8`, `us/L` median):
- `8K` Rank 0 (`m6`): `mix 435.8 | ex1 22.4 | pk 5.4 | ffn 564.7 (ane 549.2 g 453.1) | sm 4.0 | ex2 54.9 | rs 2.5`
- `8K` Rank 1 (`m6b`): `mix 436.8 | ex1 22.6 | pk 5.4 | ffn 603.4 (ane 590.5 g 475.9) | sm 4.0 | ex2 19.1 | rs 2.8`
- `64K` Rank 1 (`m6b`): `mix 568.6 | ex1 21.1 | pk 5.4 | ffn 641.9 (ane 628.1 g 441.4) | sm 4.0 | ex2 19.0 | rs 2.8`

### 3. Like-for-Like End-to-End Verify Budget (`sa_p64` Served Build, Live Two-Mac RDMA)
Live two-Mac `sa_4k` 64L (`T=8`) + unsplit single-Mac `head_T8` (`4.22 ms`) + measured 64L GPU state commit (`1.28 ms`) + embed (`0.014 ms`), compared against same-Mac `m6b` served `v8_dec8ts_sa` (`build_sa` `tree8` + commit from `arch3a_v2_run.log`):

| Context | **Live 2-Mac TP2 (`T=8` proj 64L, unsplit head)** | Single-Mac `build_sa` (`tree8` + commit) | **Live Ratio** | Live 2-Mac `T=16` proj 64L (+head+commit) |
|---:|---:|---:|---:|---:|
| `8K` | **`75.61 ms`** | `107.72 ms` | **`1.42x`** | `83.16 ms` (`2x` tree width) |
| `32K` | **`78.40 ms`** | `119.23 ms` | **`1.52x`** | `90.23 ms` (`2x` tree width) |
| `64K` | **`86.35 ms`** | `133.87 ms` | **`1.55x`** | `97.76 ms` (`2x` tree width) |
| `96K` | `90.72 ms` | *(no single-Mac `t8_96k` entry)* | - | `105.08 ms` |

Note: `ex2` shows Rank 0 still waits `36-51 us/L` (`~2.3-3.3 ms / 64L`) on Rank 1's `5K ANE + 4K GPU` FFN, and `head_T8` (`4.22 ms`) is currently unsplit. Both are straightforward follow-ups when scaling to 64 layers (along with the token-level greedy-match / accept-rate parity gate required before 64L serving).
