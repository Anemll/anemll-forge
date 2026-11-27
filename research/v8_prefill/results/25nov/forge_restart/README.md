# Forge restart after the M6 reboot, 25 Nov 2026 (Anemll: "load latest server")

- **Why:** the M6 rebooted at 10:37 and 10:45 PST, so forge and every other server were down.
- **Before loading:** all three RDMA kexts (RDMAEnabler, IORDMAFamily, AppleThunderboltRDMA) were back in
  `/Library/Extensions` (installed 10:09) and loaded, with `rdma_ctl` enabled (`kexts_loaded.txt`). macOS 27.3
  26C5047e. Anemll: the 15 Nov hang was on the earlier OS build, and settings have changed since.
- **Probe (Anemll chose "probe first, then load"):** `pkg_entry_probe.py` on `v8_dec8ts_sa/chunk_L00-07.aimodel`,
  entry `ffn_L0`, mode 2, 5 runs, journaled. Loaded in 0.3 s, median 1.58 ms (`probe_ffn_L0.log`). The kernel log had
  0 "fast retry" or 100 s timeout lines.
- **Server:** started at 11:15:01 with the served super-adapter config, the same command as on 24 Nov:
  `BUILD=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa GM=/Volumes/SSD4TB/anemll-forge-research/v8_dec8ts_sa_w/manifest_best.json
  V8_SRV_DYLIB=libgpu_v8_f8q_uwlr.dylib DEC_DYLIB=libdec_gpu_tree_uw.dylib v8_server_dec8_qk.sh`.
  - Listening on 8765 (pid 3027) as `qwen38-27b-ane`, ctx 98304, by 11:15:58.
  - Its first served request was a 5,933-token prompt: prefill 548 tok/s, decode 25.5 tok/s, tree 3.71 tok/verify.
  - Anemll confirmed "ANE server runs correctly".
- **Smoke test:** not run yet, because the server was serving a live session. Run `bench_tree/smoke_2k_v1.json` when
  Pi is idle and check checksum `9756d8d8e446b83f`.
