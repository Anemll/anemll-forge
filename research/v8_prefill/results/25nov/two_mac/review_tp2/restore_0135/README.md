# Forge restore, 26 Nov 2026 01:35 PST

Forge (pid 32845) died at 01:31:53, six seconds after Neon's `run_rdma_2mac.sh` restored it from inside its own
command. No exit line in `v8_server.20261126-013149.log` or from forge's own watchdog; the runner's plain watchdog
logged "pid 32845 exited" at 01:31:53 (`coreai_seg_logs/watchdog_v8_server.log` lines 852-860).

Restore (Claude):
1. `scripts/lock.sh acquire 8765 claude "restart forge: it exited 01:31:53 after Neon's window restore"`
2. `cd pp2srv && nohup ./start_dual.sh > restore_0135/forge_launcher.out 2>&1 & disown`: pid 33247 listening at
   01:35:35, forge watchdog armed 01:35:32.
3. Smoke (`gate_8765.sh 0` passed first):
   `python bench_tree/tree_bench.py --prompts bench_tree/smoke_2k_v1.json --rungs 2k --tasks 1,8 --label restore_smoke
   --out restore_0135/smoke.json --log .../v8_server.log --idle-s 5`
   Result: output checksum `291cfc5007e94fe6` (unchanged), 32.74 tok/s, 4.024 tok/verify; the replica reconnected
   (`dual: connected to the replica 10.1.12.62:18766`).
4. `scripts/lock.sh release 8765 claude`

The replica on m6b (pid 26146, ready 01:31:51) survived Neon's restore and needed no action.
Downtime: 01:31:23-01:31:39 (Neon's window), then 01:31:53-01:35:35. No Pi requests since 22:14:39.
