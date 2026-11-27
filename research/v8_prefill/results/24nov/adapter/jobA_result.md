# Job A result: super-adapter agent traces on Colab (24 Nov 2026)

- **Run:** `forge-sa32-a-20261124T180919Z`, owned by Codex on the M4P.
- **Hardware:** one G4 (RTX PRO 6000 Blackwell, 97,887 MiB, 11.20 CU/h), assigned 12:32:56 PST after hours of HTTP
  503. Released at the 40 CU budget deadline, 15:32 PST (guard_release_verified).
- **Model:** the dense rank-32 super-adapter stand-in (`dense_standin.py` on the sa32 export), dense parity max rel err
  5.4e-5. Served BF16 with vLLM 0.34.0.
- **Agent:** Pi 1.0.2 through `forge_proxy.py`, which logs the exact token ids per request.
- **Drive:** `My Drive/anemll-forge/super_adapter_traces/forge-sa32-a-20261124T180919Z/`. Report: `REPORT_1.md`
  in `forge-superadapter-colab/` on the M4P.

| Source | Sessions | Generated tokens | Training use |
|---|---|---|---|
| SWE-smith (SWE-smith-py 77cab905 / -go d2f6ecc2, MIT) | 229 (151 Python, 78 Go) | 663,182 | yes |
| Forge bench seeds (Anemll's own) | 30 | 35,141 | yes |
| harness-hub scale800 | 129 (+8 in flight) | 358,342 | NO: quarantined (`training_admissible: false`) |

- **SWE-smith task pool:** 543 instances qualified (465 Python, 78 Go, 110 repositories, at most 5 per repository).
- **First 37 sessions** (scale800 + bench): scale800 median 2,221 tokens, 6 turns, 6 tool calls.
- **SWE-smith sessions:** median about 1.1K generated tokens.

Timeline:
1. scale800 was used until 13:50. On 24 Nov Anemll switched the queue to SWE-smith, after the M5 Max agent flagged
   that every scale800 task carries harness-hub's `training_admissible: false` (`colab_request_1_addendum_2.md`).
2. The M5 Max MLX run (`m5max_request_1.md`) was cancelled before it made traces.

Next: Job B, the drafter re-distill (`colab_request_2_jobB.md`). The CPU preflight passed (parity 9.49e-6, 14/14
tokens). It needs a G4 and Anemll's budget approval.
