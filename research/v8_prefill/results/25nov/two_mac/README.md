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

## PP2 inside the server (`pipe/pp2/pp2_engine.py`, 15:08-15:25 PST)

`V8PrefillPP2` subclasses the served `V8Prefill`. It runs layers 0-31 with the shared schedule, streams blocks to m6b
and applies the handback:

- B's KV rows into the bridge's INT8 KV;
- B's own e4m3 V-copy rows into this GPU's V copy;
- B's DeltaNet states via `v8_set_state`, before the served `_handover`;
- taps and snapshot captures, merged in position order;
- the head, run here.

Warm continuations first push B's KV rows `[remote_ok, p0)` and its states at p0 from the bridge. The hook in
`v8_server.py` is active only with `PP2_PEER` set, so the served server is unchanged. The test server
(`scratchpad pp2srv/`) symlinks the served `v8_work/pipe`, except for `v8_server.py`, which differs only by the hook.

**Test** (`e2e/`, then `e2e_fix/`):
- Requests: smoke 2K (tasks 1, 8), `realistic_v1` 8K and 32K task 0, `long_agent_v1` turns 0-4 (8.6K to 18.2K, warm
  continuations with decode in between).
- Servers: a fresh PP2 server (`PP2_MIN=1024`), then a fresh served single-Mac server, the same requests in the same
  order.

**First window: one bug.** Smoke, 8K and 32K matched. Long-agent turn 3 differed from its first token. That turn
started 64-aligned, so it ran locally on m6, and a local V8 run reads the e4m3 V copy that PP2 had written for layers
32-63. The copy's real layout is `[8 half-heads, Lmax, 128]` (`kernels_f8.metal` `f8idx`), not `[4, Lmax, 256]`,
so the handback wrote other rows. Fixed in `vcopy_view`. `PP2_CHECK=1` now decodes those rows after every PP2 run
and compares them with INT8 V x scale. The first window's slow bridge feeds (3.0 / 4.3 s against 0.25-0.48 s) went
away with the fix.

**Second window, fixed:**
- Every output checksum equals the single-Mac server's: smoke 9756d8d8e446b83f, 8K ac77d478f819e666, 32K
  9d5773eec9a61b4b, long 4fd7850ec283e09c. Two fresh single-Mac runs gave the same long checksum.
- V-copy check: 0.033-0.034 mean relative error on every PP2 run (e4m3 rounding).

| Request | New tokens | Single m6 | PP2 | Speedup |
|---|---|---|---|---|
| 8K code prompt, cold | 7,562 | 14.3 s | 7.5 s | 1.91x |
| 32K, on the cached 7,424-token system prompt | 24,714 | 52.6 s | 26.5 s | 1.98x |
| long turn 0, cold | 8,622 | 16.2 s | 9.3 s | 1.74x |
| long turn 1, warm | 1,824 | 4.1 s | 3.4 s | 1.21x |
| long turn 2, warm | 4,404 | 8.9 s | 5.5 s | 1.62x |
| long turn 3, warm, 64-aligned start (local) | 1,337 | 3.1 s | 3.3 s | 0.94x |
| long turn 4, warm | 2,020 | 5.1 s | 3.8 s | 1.34x |
| **total prefill** | | 104.3 s | 59.3 s | **1.76x** |

- The warm push is small: 82 / 50 / 1,408 KV rows plus 40-63 MB, 0.05 s.
- Decode cost per cycle is the same on both servers.
- Forge restored with the served command after each window. The served server is listening (pid 64979).

## Next

- Allow 64-aligned PP2 starts (`can_start` already guards KV segment crossings): turn 3 ran local only because
  p0 % 128 = 64.
- The 0.4-0.6 s pipeline-fill wait caps short warm spans at 1.2-1.6x. Overlapping the warm push and the first
  blocks, or finer blocks for the first unit, would help.
- Pi session A/B with PP2 on (needs Anemll's OK to serve it), and a 64K/96K rung.
