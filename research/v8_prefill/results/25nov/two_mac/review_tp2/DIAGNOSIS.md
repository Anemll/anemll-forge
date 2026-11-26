# Why the live two-Mac TP2 run is ~40 ms slower than the bench (25 Nov 2026, 21:28-22:05 PST)

Claude's diagnosis of the gap found in `window1/`. Code: a copy of Neon's `a2b24a5` with per-stage timers and test
modes (`tp2_arch3a_v2_stages.m`, sha recorded per run). Neon's worktree was not touched. Every run had a lock, a
watchdog, journal lines and cache cleanup.
- Forge windows (gate plus both locks): 21:28:33-21:29:17, 21:31:05-21:31:24, 21:33:06-21:33:25, 21:37:00-21:37:23,
  21:56:53-21:57:30. Forge was restored each time.
- All other tests ran on m6b alone, with only the replica paused.

## Answer

**The live slowdown comes from the TP2 process holding a TCP connection over the Thunderbolt link.** It is not
the network traffic, the RDMA objects, the data, or the other Mac's compute.

- **What slows:** with such a connection open, even idle, the same process's ANE FFN call on m6b takes ~1000-1060 us
  instead of ~570-630 us, and its GPU mixer is about 20% slower.
- **What doesn't:** an idle localhost connection in the process, or heavy Thunderbolt traffic from another process
  (up to 4.7 GB/s either way), leaves the process fast.

## Evidence: rank 1's ANE FFN call (5K channels, `tp1_ffn6k_sa_4k`, T=8, m6b), median per layer

| Condition | ANE call (us) | Source |
|---|---:|---|
| Standalone ANE calls, nothing else | 457-464 | `ab_m6b/` |
| Plus RDMA device open, MRs registered (malloc and Metal), UC QP in INIT | 429-457 | `ab_m6b/` |
| Live loop, solo (no peer; exchanges = 23 us busy-wait) | 566-632 | `solo_m6b/`, `data_m6b/` |
| Bench `--bench-single` (hybrid FFN, same Mac, same window) | 566 | `solo_m6b/` |
| Solo + incoming TCP from m6 in another process (146 MB/s bursts / 4.7 GB/s) | 570-629 / 573-627 | `traffic_m6b/` |
| Solo + outgoing TCP to m6 from another process (145 MB/s / 4.7 GB/s) | 549-627 / 611-653 | `traffic_m6b/` |
| Solo, realistic or large inputs (max abs up to 465, as live) | 569-632 | `data_m6b/` |
| Solo + the one-time parity pass first | 579-636 | `data_m6b/` (solo_part1) |
| Solo + one idle TCP connection from localhost, held by the process | 570-628 | `idle_socket/` |
| **Solo + one idle TCP connection from m6 over Thunderbolt, held by the process** | **1000-1062** | `idle_socket/` |
| Live two-Mac, RDMA exchange | 1010-1086 | `window2-5/` |
| Live two-Mac, RDMA torn down, TCP exchange | 1084-1096 | `window5/` |
| Live two-Mac, RDMA connected, exchanges replaced by busy-wait | 1000-1056 | `window3/` |
| Live, peer on m6 does no compute (exchanges only), TCP / RDMA | 1091 / 1006 | `nocompute_peer/` |
| Live TCP with user-interactive QoS / 150 us spin / busy-poll recv | 951-1194 | `window6/` |

**The GPU mixer is slower too:** 529-729 us per layer with the Thunderbolt connection, against 443-642 us solo.

**Hardware ruled out:** the two Macs bench the same (`window2/bench_single_m6*.log`): rank 1 64L 70.68 / 73.18 /
81.41 / 85.24 ms on m6, against 70.10 / 72.63 / 81.25 / 84.65 ms on m6b.

## Also found

- **Harness bug in `a2b24a5`'s timed loop:** `x` accumulates every layer's output and is never reset. By the 32K pass,
  all 40960 values are non-finite (`window4/`, XSTATE lines), so the timings after 8K ran on NaN data. Timing turned
  out not to depend on it, but the loop should reset `x` each iteration.
- **The bench's mixer differs from the live one:** it calls `encodeHalfMixer` with `add_res=1` and real residual
  buffers, while the live loop passes `add_res=0`. That's harmless for timing, but it's a difference to remember.

## What this means for TP2

- **Without the connection effect:** the live loop runs at bench speed. Solo rank 1 64L is 71.3 / 73.1 / 81.1 /
  85.1 ms; add the real exchange (~40-90 us per layer, measured) plus the head and commit.
- **Suggested fix (Neon):** keep the compute process free of any Thunderbolt socket. Each Mac runs a small network
  helper process for the RDMA QP or TCP, and the compute process hands its 80 KB halves over shared memory
  (shm or IOSurface plus an atomic flag or semaphore).
  - The cross-process heavy-traffic tests above suggest that restores solo speed.
  - Then rerun the live two-Mac test.
- **Root cause unknown.** Something per process tied to a socket on the Thunderbolt interface. One hypothesis to
  check later: the side-loaded RDMA kexts on these Macs (see the earlier ANE-hang history). Any kext test is
  Anemll's call.
