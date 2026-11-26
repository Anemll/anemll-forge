# Window 8, 26 Nov 2026 04:16-04:33 PST: the dual replica replaced by the two-Mac TP2 verifier (Anemll: "review, replace", "keep it running")

**Serving now:** forge on 8765 from `C/tp2srv/start_tp2.sh` (pid 71958, `TP2_VERIFY=1`, no `DUAL_PEER`), with TP2 workers:
- m6: helper 73909 and worker 73910 (`C/tp2srv/tp2/bin`);
- m6b: helper 42309 and worker 42310 (`~/tp2/deploy`).

The dual replica is stopped. C = `/Users/anemll/Documents/Codex/ios-prefill-20261030`.

## Deployment
- **`C/tp2srv/`**
  - Symlinks to every `pp2srv` entry, except `v8_server.py`, which is the served copy plus Neon's 4-line `TP2_VERIFY` hook (identical to `3328ab1`).
  - `v8_server_tree_pp2.sh` with `P=tp2srv`.
  - `start_tp2.sh`: the `start_dual.sh` env without `DUAL_PEER`, plus `TP2_VERIFY=1`, `TP2_SOCK=/tmp/tp2srv_r0.sock` and `TP2_CTRL_SHM=/tp2srv_ctrl_r0`.
- **`C/tp2srv/tp2/`**
  - `src/` and `tp2_verify.py` are pinned to `3328ab1`, plus one fix (below).
  - `start_workers.sh` and `stop_workers.sh` are mine. Fixes over Neon's script:
    - peer 10.1.12.62 (`192.168.100.2` is not reachable from m6);
    - m6's own Core AI bridge dylib (the path Neon used exists only on m6b);
    - Core AI loads journaled on both Macs (label `tp2srv`, 9 + 9 packages);
    - deploy-only socket, shm and port names (port 19610).
  - The worker caches are kept: a deployed model. Restarting the workers takes 18 s.
- **Fix in the pinned `tp2_worker.m:1072`:** the head argmax RDMA exchange is sent at the full `msgBytes` again.
  - Neon's 64 B form (new in `3328ab1`) killed both helpers on the first verify with `RDMA wc err: local length error`.
  - `aad2480` had kept it uniform "for UC recv ring". Neon's worker test ran the helpers in `tcp` mode only.
  - In the first switch (04:21) every cycle fell back to the single-Mac verify for that reason (`tp2_*.log`). The rows below are the rerun after the fix (`tp2b_*`).
- **Rollback (one command):** `review_tp2/rollback_tp2.sh`. It stops forge and the workers, runs `pp2srv/start_dual.sh`, starts the replica and smokes against `291cfc5007e94fe6`.

## Same prompts, served dual vs TP2 (tok/s, token-weighted)

| Bench | Dual (04:16) | TP2 (04:28) | Change | Outputs |
|---|---:|---:|---:|---|
| 2K smoke, greedy (code + chat) | 30.52 | **39.62** | +30% | differ (fp16 path) |
| 2K, sampled `--temp 1 --think 1 --seed 7` | 29.75 | **34.16** | +15% | differ |
| realistic 32K, task 1 | 56.26 | **74.01** | +32% | **identical** (`ca7b5ee3254b2679`) |
| long agent, turns 0-2 (8.6K / 10.4K / 14.9K) | 52.26 | **68.87** | +32% | turns 0 and 2 identical |

- **TP2 verify** is 79-89 ms at 2K, 96-107 ms at 8-15K and 107 ms at 32K. The single Mac runs 107-128 ms at the same contexts.
  - These are above window 7's 77-81 ms. The first verify after each new prompt took 175-994 ms.
- **Handover:** 50-170 ms per request (push / pull), and 488 ms after the 32K prefill.

## Memory (m6, 32 GB): the open risk
- Forge 5.1-6.4 GB plus the rank 0 worker 5.4 GB physical footprint. Swap went from 846 MB to a 5,488 MB peak.
- System-wide free fell to 16% during the 32K and long benches, and was back at 76% when idle.
- Idle, both processes are mostly compressed or swapped: forge has 476 MB resident, the worker 141 MB. That explains the slow first verify per prompt.
- **Kill risk:** forge's own watchdog logged "swap 846 -> 5488 MB (forge footprint 6791 MB): logged only". Its kill rule is swap +6144 MB and footprint +1024 MB, and the footprint part is already met. A long, large-context Pi session could trigger it.
- **Real fix:** Neon's Option B (TP2 prefill, which drops `build_sa` from m6), or worker GPU weights mapped from file (clean pages) instead of anonymous buffers.
- m6b (24 GB) is fine: 88% free, swap 709 MB.

Raw logs: `../run_window8.out`, `dual_*.log/json`, `tp2_*.log/json` (fallback run), `tp2b_*.log/json`, `tp2_server.log`, `start_workers*.log`.
