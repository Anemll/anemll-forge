# Data behind Figures 2 and 3 and Tables 8, 9 and 11

Matched run of 27 Nov 2026: one M6 with the one-Mac hybrid against two M6 Macs on the 27 Nov two-Mac build (same Forge C1 weights, draft model and `realistic_v1.json` prompts).

| File | Contents |
| --- | --- |
| `prefill_matched_27nov.csv` | Cold prefill per prompt length: one Mac, the earlier 27 Nov two-Mac build with the desktop idle, and the matched two-Mac run. |
| `decode_summary_27nov.csv` | Token-weighted decode per mode and context, per-task geometric-mean speedup and tokens accepted per verify. |
| `decode_per_task_27nov.csv` | Decode tok/s per task, mode and context (`--think 0`: 8 tasks at 2K-96K; `--think 1`: 3 tasks at 2K-32K). `mt-bench-t0:0` (a 9-17-token reply) appears only in the summary. |

**Source.** The values are parsed from the reference tables of `docs/TP2_BENCHMARK_PLAYBOOK.md` (commit `f4c1462`), which recorded the `tree_bench.py` summaries of that run. `tree_bench.py` measures decode as (completion tokens - 1) / (last token time - first token time) on the client. Its raw JSON outputs went to `/tmp` and were not archived, so these tables are the record. The server logs of both runs are kept (`v8_server.20261127-113616.log` for one Mac, `v8_server.20261128-003450.log` for two Macs, 27 Nov 13:01-13:08); their per-request tok/s is measured on the server and differs slightly from the client figure.

**Runner and prompts:** [`tree_bench.py`](https://github.com/Anemll/anemll-forge/blob/RDMA/research/v8_prefill/bench_tree/tree_bench.py) and [`realistic_v1.json`](https://github.com/Anemll/anemll-forge/blob/RDMA/research/v8_prefill/bench_tree/realistic_v1.json) (sha `693e3097d942e5a5`) on branch `RDMA`.
