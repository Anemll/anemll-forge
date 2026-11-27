# Forge restart, 24 Nov 21:31 PST (Anemll: "restart")

- Why: forge's watchdog killed the served model (pid 88761) at 18:26:10 when M6 swap rose 733 -> 7035 MB. At 18:29 a
  qwen35-9b Core AI server from `anemll-loop-27b` (port 8767, not ours, left running) started.
- Command (served super-adapter config, same as the 09:33 start): `BUILD=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa
  GM=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa_w/manifest_best.json V8_SRV_DYLIB=libgpu_v8_f8q_uwlr.dylib
  DEC_DYLIB=libdec_gpu_tree_uw.dylib v8_server_dec8_qk.sh`. New pid 17370, serving 21:33:43, footprint watchdog armed.
- Smoke (`bench_tree/smoke_2k_v1.json`, tasks 1,8): output checksum `9756d8d8e446b83f` = the 24 Nov 06:58 adapter
  smoke, tok/verify 3.639 (same). Speed 18.40 tok/s vs 30.07: verify 180 ms per cycle vs 106 ms, because the 8767
  server was serving a Pi session (pi-chat-coreai and pi active) during the smoke. Raw: `smoke.log`, `smoke.json`.
