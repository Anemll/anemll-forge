# Window 10, 26 Nov 2026 06:39-06:49 PST: live test of Option B (TP2_ONLY: two-Mac TP2 prefill + decode)

- **Code:** Neon's `ac183d5` pinned in `C/tp2osrv`, plus my `cycle()` drop-path fix.
- **Packages:** exported on m6b by `~/tp2/export_pf64/run.sh` into `~/tp2/model64_sa_4k_pf64`; rank 0 copy at `/Users/anemll/tp2deploy/tp0_pf64` (hashes match m6b).
- **Launcher:** `C/tp2osrv/start_tp2_only.sh`, with the served checkpoint, drafter and env, plus `TP2_ONLY=1`.
- **Afterwards:** the served TP2 build (tp2srv) was restored and smoked (`56bff81f2fcd1d89`).
- **First attempt** (`../window10_try1/`): a false abort. TP2_ONLY logs `tp2: BANNER ... connected=True`, not `tp2: connected`.
- **Cold compile** of the 16 new packages: 79 s on m6, 76 s on m6b (06:31). Cached restart: 2 s.

## Against the served build (TP2 decode + single-Mac V8 prefill; window 9b, same prompts)

| | Served build (9b) | TP2_ONLY (Option B) | Change |
|---|---:|---:|---:|
| Cold prefill 7.7K | TTFT 15.2 s (~506 tok/s) | 17.7 s = **435 tok/s** | 0.86x |
| Cold prefill 32K | ~500 tok/s (dual 25 Nov: 62-65 s for 32,275) | 78.9 s = **409 tok/s** | ~0.8x |
| Cold prefill 64K | ~156 s estimated (32K cold + 33K at 354 tok/s) | 171.8 s = **379 tok/s** | ~0.9x |
| Continued prefill, long turns 1-6 | 332-436 tok/s | **381-412 tok/s** | about equal |
| Short continuation (21 tok) | 280 ms (TP2 short feed) | **200 ms** | |
| Decode 8K / 32K / 64K | 84.2 / 79.6 / 70.6 tok/s | **87.3 / 82.3 / 76.3** | +4 / +3 / +8% |
| Verify at 64K | 142.9 ms | **86.9 ms** | |
| Cycle, long turns 3-6 (short replies) | 166 / 479 / 431 / 233 ms | **93 / 94 / 97 / 99 ms** | no first-cycle stall |
| 2K smoke greedy / sampled | 39.5-40.2 / 38.0 tok/s, TTFT 2.2-3.4 s | **42.3 / 38.4**, TTFT 1.1 s | |
| Long-agent turns 0-2 | 67.6 tok/s | **70.3** | |

- **Prefill-heavy outputs are identical** to the served build: realistic 32K and 64K `1681b92d273f64ad`, and all seven long-agent turns. The 2K smoke differs at near-ties.
- **0 push and 0 pull:** no state handover, because TP2 holds the only state.

## Memory (m6, after the 64K run)

| | Served build (9b, after 64K) | TP2_ONLY |
|---|---:|---:|
| Forge footprint | 7.9 GB | **2.8 GB** |
| Forge ANE peak | 15 GB | **1.3 GB** (drafter and head only) |
| Worker, m6 / m6b | 1.76 / 1.74 GB | 1.88 / 1.86 GB |
| Swap / system free | 5.05 GB / 13% | 2.08 GB / **56%** |

## Open
- **TP2 prefill is ~400 tok/s across both Macs**, below single-Mac V8 (~500 cold) and far below PP2 (951-1,106) and the plan's 750-1,000 target.
- **No automatic fallback in TP2_ONLY:** a worker crash fails requests until a manual rollback.
- **`tp2_bridge.py` maps the embedding with `np.load(mmap_mode="r")`.** That's safe here because the served checkpoint is internal, but Neon's `start_tp2_only.sh` points at the exFAT SSD (SIGBUS risk, de4d9fd). It also uses a different checkpoint and drafter dir than the served build.
- **Option B package caches are kept** on both Macs (journaled `tp2o`, about 2.2 / 2.6 GB of aned cache). Delete them with the same executable if Option B is dropped.
