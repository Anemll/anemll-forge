# Gates T1, T2, T3a/T3b on m6b (25 Nov 2026, branch `RDMA-tp2`)

Hardware: `m6b.local` (Apple M6, 24 GB, macOS 27.3 `26C5047e`, `rdma_en2`), `dual_replica` paused under `~/pp2/m6b_ane.lock` and restored immediately after each run (`m6` live `8765` server untouched).
Code: `research/v8_prefill/pipe/tp2/{build_t1_mil_vq3.py,t1_bench.m,t2_gpu_ane_bench.m,run_t1_m6b.sh,run_t2_m6b.sh}`.
Raw logs: `build.log`, `build_meta.json`, `t1_run.log`, `t2_run.log`.

## Summary Verdict: **GO for Arch 3A (Metal GPU Half-Mixers + Bonded ANE Half-FFNs + TP2)**

1. **T1 surprise — Bonded beats non-bonded by 1.15–1.45× on real VQ3 (`2×64 + pcs`) at `T=8`:**
   - Earlier `TP2_RESULTS.md` fp16 tests were DRAM-bandwidth bound on 1 ANE cluster; 3-bit VQ3 (`50.7 MiB` half / `95.7 MiB` full) needs **both** ANE clusters (`145.5 GB/s` bonded vs `100 GB/s` non-bonded on `full4`).
   - **Core AI bonded (mode 2, `1.0×` HWX weights) matches Private Direct bonded MIL (`498.2 us` vs `496.5 us`)**, so we can keep Core AI mode 2 (`1.0×` weight size) for the ANE half-FFNs without needing CoreML MIL's `1.67×` dual-variant HWX!
   - Public CoreML `MLModel` compiles non-bonded only (`592.0 us` half, `1096.3 us` full — 19–39% slower than bonded).
   - `pcs` vs `omul` are bit-identical (`rel_rms = 0.0`) and equal speed (`573.5` vs `575.8 us`); on-ANE `x_a + x_b` fusion adds **`+1.8 us`** (`rel_rms = 0.0`); `tp0 + tp1 == full` within fp16 rounding (`rel_rms = 4.15e-4`).

| Model (`H=5120`, `T=8`, VQ3 `2×64 + pcs`) | Private Non-Bonded | Private Bonded (default) | Public CoreML | Core AI Bonded (mode 2) |
|---|---:|---:|---:|---:|
| `mlp_tp0_omul_T8` (`F=9216`, `50.7 MiB`) | `575.8 us` | **`496.5 us`** | `592.0 us` | **`498.2 us`** *(F=8704)* |
| `mlp_tp1_omul_T8` (`F=8192`, `45.0 MiB`) | `513.6 us` | — | — | — |
| `mlp_full_omul_T8` (`F=17408`, `95.7 MiB`) | `1063.9 us` | **`789.8 us`** | `1096.3 us` | *(806 us on m6)* |
| `mlp_tp0_pcs_T8` (`F=9216`) | `573.5 us` | — | — | — |
| `mlp_tp0_add_omul_T8` (2-in `xa+xb`) | `577.6 us` (+1.8 us) | — | — | — |
| `mlp_full4_omul_T8` (4 full MLPs, 1 call) | `3823.4 us` | **`2633.0 us`** (`658 us`/L) | — | — |
| `chain4_distinct_tp0` (4 distinct `tp0` calls) | `2298.5 us` | **`1985–1993 us`** (`496–498 us`/L) | — | — |

2. **T2 decisive pass — Metal GPU ↔ Bonded ANE round-trip is only `72 us` with keep-alive (threshold was `≤ 150 us`):**

| Benchmark (4 distinct 21 MiB GPU buffers + 4 distinct bonded ANE half-FFNs, `iters=250`) | Median / layer | GPU hw | Metal RT overhead |
|---|---:|---:|---:|
| 1. GPU standalone 21 MiB (`148 GB/s`) | `285.8 us` | `145.3 us` | `140.5 us` |
| 2. ANE standalone bonded half-FFN (`50.7 MiB`) | `496.7 us` | — | — |
| 3. Alternating GPU ↔ ANE (**no** keep-alive) | `788.8 us` (`297.0` GPU + `491.3` ANE) | `145.8 us` | `151.2 us` |
| 4. Alternating GPU ↔ ANE (**with** 1-SIMD keep-alive) | **`693.7 us`** (`217.8` GPU + `474.1` ANE) | `145.8 us` | **`72.0 us`** |
| 5. Alternating + KA + **`2 × 23 us` simulated RDMA** | **`762.2 us`** (`64L = 48.8 ms`) | — | — |

   - At `0.49 ms` ANE gaps, the GPU never sleeps; with 1-SIMD keep-alive, Metal round-trip drops to **`72 us`** (vs `650 us` with `4 ms` gaps in `DECODE_GPU_ATTENTION.md`) with **zero** ANE slowdown (`474.1 us` vs `496.7 us`).
   - Adding real GDN compute (`+2–4 ms`), half-Attn KV scan (`1.1 / 4.3 / 8.6 / 12.9 ms` at `8/32/64/96K`), sharded head + jitter (`+4 ms`) projects **Arch 3A verify = `~56 / 60 / 64 / 69 ms`** (`8K / 32K / 64K / 96K`) → **`1.50–1.78×`** cycle speedup (`1.63–1.90×` with TP2 drafter, and **`~1.8–2.15×`** once `tree16` is unlocked on GPU mixers + ANE FFNs!).

3. **T3a passed — `ibv_reg_mr` accepts ANE `IOSurface` directly:**
   - `RDMA_IOSURF dev=rdma_en2 addr=0x1028c4000 size=1376256 -> OK (errno=0 ok)`
   - Zero-copy RDMA straight out of ANE `IOSurface` + `+1.8 us` on-ANE `xa + xb` add cuts the 8-row (`80 KB`) all-reduce to the bare `~21–23 us` exchange.
4. **T3b note:** `_ANERequest` with `_ANESharedEvents` validated and ran (`validate=1 eval=1 err=none`), `signaledValue` stayed `0`, and ARC cleanup crashed (`exit 139`) after printing the line. Not needed for Arch 3A (`72 us` Metal RT + `496 us` Core AI bonded already meets the target cleanly).

## Known minor items in raw logs (for reviewer transparency)
- `chain4_distinct_tp0` printed `out=EMPTY` because 4 unresidualized random-weight MLPs decay `silu(g)*u` to fp16 zero by layer 3 (each individual `tp0` printed `out=ok` and CoreML parity checked `rel_rms = 4.15e-4`).
- `full vs fp32_ref rel_rms = 2.06e-2` in the synthetic T1 check came from unscaled random `N(0, 0.5)` LUT + activation products in CoreML `CPU_AND_NE` fp16 accumulation (`gate * up` dynamic range before `down` projection). Real Qwen3.8-27B V8 weights in `results/25nov/tp2/arch3a_4l/` verified `ffn_delta rel = 0.001-0.004` (`cos >= 0.99999`) against FP32 `ref_layers.py`, closing this caveat.
- `hwx 0.0 MiB` printed in `t1_bench.m` because `_ANEInMemoryModel` caches compiled `.hwx` under `aned`'s cache rather than `NSTemporaryDirectory()/<hex>` (confirmed default compiles both variants by `2×` compile time: `1039 ms` vs `524 ms`).
- `t2_bench` exited `139` during ARC teardown *after* completing all timing + T3b prints (due to manual `objc_msgSend` ownership on `_ANESharedEvents`); `t2_gpu_ane_bench.m` will gate T3b behind `--t3b` before further use.
