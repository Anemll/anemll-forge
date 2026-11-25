# Two M6 Macs for forge V8: PP2 prefill prototype and decode studies (25 Nov 2026, branch RDMA)

Plan and analysis: `PROPOSAL.md` (sections 6-8 hold the review corrections, the measured launch cost and E0).

## Setup

- **Macs:** m6 (32 GB, serves forge on 8765) and m6b (24 GB, idle), both macOS 27.3 26C5047e, one TB4 cable, IP
  10.1.12.6 / 10.1.12.62.
- **Code:** `research/v8_prefill/pipe/pp2/` (branch RDMA):
  - `pp2_stage.py`: the served V8 prefill schedule (`v8_engine.V8Prefill.run`) over a layer range;
  - `pp2_net.py`: TCP framing;
  - `pp2_run.py`: `selftest` / `serve-b` / `run-a`;
  - `make_x0.py`: prompt embedding rows (real repo text, 32,768 tokens).
- **m6b copy of the served build** `v8_dec8ts_sa` (11 GB, head 613 MB) and its GPU tables, compiled there in mode 2
  (one package at a time, about 3.5 min each).
- **m6b aned cache** is root-only (ACL not granted). The GPU side therefore reads byte copies of m6's eight HWX files
  from `~/pp2/hwx/` (`--hwx-map`), which is what the GPU tables were built from. The same package compiles to the same
  aned path on m6b as on m6.
- **Engine environment:** the full served set (QK8=1, LRM=1, F8=x, QKE=tg, ...). The engine's variant line now
  matches the served one (`K8V16=true QK8=true`, f8v kernels); without QK8 / LRM it did not.

## Results

| Test | Result |
|---|---|
| TCP over the TB link (`raw/net_bench_tcp.txt`) | 640 KiB blocks 4.34 GB/s (0.15 ms each), 540 MiB burst 4.72 GB/s, 10 KB ping-pong 73 us |
| m6b, layers 32-63 unsplit vs 32-47 then 48-63, 2K tokens (`raw/m6b_selftest_L32-63.jsonl`) | **bit-identical**: every block output, last hidden, KV rows, DeltaNet states, taps |

Timing in that first selftest is not usable: the unsplit run was the first (cold) pass, and m6b was compiling
layers 0-31 at the same time.

### Stage B alone on m6b, warm (`raw/m6b_stageB_warm.jsonl`)

Layers 32-63 unsplit vs split at 48, two reps each, every rep bit-identical:

| Prompt | 32 layers | tok/s |
|---|---|---|
| 2K | 1.69 s | 1,209 |
| 8K | 6.95-7.33 s | 1,118-1,180 |
| 32K | 32.0-32.5 s | 1,004-1,019 |

The two 16-layer halves add up to the 32-layer time: a split inside one Mac costs nothing.

### Forge window on m6 (14:49-14:57 PST; Pi idle since 11:15, no connection on 8765)

**M6 single-Mac baseline and real-hidden split** (`raw/m6_selftest_L0-63.jsonl`). All 64 layers + head, the same code
and engine variant as served, journaled loads. Unsplit vs stage A (0-31) then stage B (32-63) in one process:

| Prompt | Unsplit, 64 layers | Stage A (0-31) | Stage B (32-63) | Bit-identical |
|---|---|---|---|---|
| 2K | 3.55 s, 578 tok/s | 1.66 s | 1.77 s | yes, logits included |
| 8K | 14.30 s, 573 tok/s | 7.09 s | 7.35 s | yes |
| 32K | 64.46 s, 506 tok/s | 31.95 s | 32.58 s | yes |

The baseline matches the served prefill (this morning's 5,933-token prompt: 567 tok/s). The first run of this
test was stopped at 32K by the swap guard (`raw/m6_selftest_swap.log`, swap 0 -> 1,121 MB): it kept full copies of
every tap, KV layer and block. The rerun compares sha1 hashes instead.

**Two Macs: stage A on m6, stage B on m6b over TCP** (`raw/pp2_two_mac.jsonl`, `raw/m6b_serve_b.jsonl`):

| Prompt | Single m6 | Two Macs | Speedup | m6b first-block wait | Handback |
|---|---|---|---|---|---|
| 2K | 3.55 s (578 tok/s) | 2.15 s (**951 tok/s**) | **1.65x** | 0.43 s | 73 MB |
| 8K | 14.30 s (573) | 7.41 s (**1,106**) | **1.93x** | 0.47 s | 175 MB |
| 32K | 64.46 s (506) | 32.30 s (**1,010**) | **2.00x** | 0.42 s | 578 MB |

- At every length the result equals the single-Mac reference bit for bit: the last hidden, the logits (head on m6),
  the 8 handed-back KV layers and the 24 DeltaNet states.
- The 0.4-0.5 s first-block wait is the pipeline fill: it costs most at 2K.
- At 32K the 334 MB of blocks took 0.16 s of send time. The 578 MB handback (KV + states) arrived 0.61 s after stage A
  finished, which includes the end of stage B.
- Wall time excludes the head (8-14 ms; one 2K rep showed 2.16 s, outside the wall time and not explained).

**Forge restored** (`forge_restart/`):
- Restarted at 14:57:29 with the served command; listening at 14:57:31.
- Fresh smoke (`smoke_2k_v1.json`, tasks 1,8): checksum **9756d8d8e446b83f** (matches), tok/verify 3.639. Speed
  17.15 tok/s, because the first request after the restart was cold: 420 ms/cycle, and 17.1 s to prefill 74 tokens.
- A second smoke on the warm server: 30.63 tok/s (24 Nov: 30.07), verify 107.5 ms. Its checksum (e0d5b29e7ba45600)
  differs because a used server's prefix cache changes replies (the known history effect).

## Next

- Serving integration: a PP2 mode inside `v8_server.py`'s V8 prefill. Layers 0-31 run on the bridge; for 32-63, m6b's
  KV rows go into the bridge's INT8 KV and its DeltaNet states into the bridge's state buffers. The e4m3 V-copy rows
  are copied too, so later continuations stay exact. Warm follow-ups first push m6's current 32-63 state to m6b.
  Spans under about 1-2K tokens stay local, because the fill wait costs most there.
- Snapshots inside a PP2 span (`snap_at`): m6b captures its layers' states at the cut positions.
