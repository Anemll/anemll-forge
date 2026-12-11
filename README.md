# ANEMLL Forge

> **Research Preview (`v0.1.x-alpha`, branch `qwen4-35B`):** For **Qwen4-35B-A3B** (56.4B MoE + Engram PLE) on **iPhone 18 Pro / A20 Pro (`h19p`)** and **M6 (`h18g`)** — CoreAI ANE Mode-2 INT8 (`46 ANE calls/cyc`, `54–64 tok/s` decode, `753 tok/s` 4K prefill) + standalone Metal 4 NAX + NVMe streaming — see **[`README_QWEN4_35B_ALPHA.md`](README_QWEN4_35B_ALPHA.md)** and the Hugging Face weights bundle [`anemll/Qwen4-35B-A3B-CoreAI-ANE`](https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE).

**A research project for inference of large language models on the Apple Neural Engine.** ANEMLL Forge shares inference code, quantization and conversion workflows, experiments, and lessons about Core AI, Core ML, compiler behavior, and ANE architecture.

The first model is an independent ANEMLL adaptation of **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)**, developed by the **Qwen Team / Alibaba Cloud**. The release runs a **Core AI target with a Swift bridge and the matching Core AI DFlash2 speculative drafter**. Both target and drafter are included in the model bundle. Core ML conversion code and research findings remain available for reproduction and learning.

**Release 0.2** replaces the quantized weights: every MLP matrix is a three-bit vector lookup table, the token mixers get online Hadamard rotations, and the weights are fitted by GPTQ and quantization-aware training (QAT) against the BF16 model. On the M6 ANE, KL-512 to BF16 falls from 0.184 to **0.052** and top-1 agreement rises from 86.0% to **91.9%**, at the previous packages' speed and with less compiled ANE memory. Details: [quantization](docs/QUANTIZATION.md#release-02-three-bit-mlp-and-token-mixer-rotations).

**Release 0.2.1** (19 October 2026, M6) runs the same release 0.2 weights with up to **192K context** (196,608 tokens), from [anemll/anemll-forge-qwen3.8-27B-192K](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-192K). Memory changes make it fit on a 32 GB Mac: an INT8 key and value cache (32.25 KiB per position, a third less than release 0.2's cache), drafters that use the target's output head (0.74 GB of Neural Engine memory instead of 1.60 GB, same speed), prefill rows chosen per context entry, and one cache allocated at a time as the context grows. See the [release 0.2.1 notes](docs/RELEASE_NOTES_v0.2.1.md) and [how to run it](#long-context-release-021-m6).

The [quantization training guide](docs/QUANTIZATION_TRAINING.md) covers the included GPTQ, centroid fitting, QAT, corpus generation and export materialization code, with source provenance and reproduction limits.

**Paper:** [Three Bit MLP Vector Quantization in Apple Neural Engine (PDF)](docs/papers/anemll-forge-v02.pdf) — release 0.2 methods, diagrams, evaluations and references.

## Two-Mac tensor parallel (TP2), branch `RDMA-tp2`

This branch splits every layer of Qwen3.8-27B (Forge C1 build) across two M6 Mac minis joined by one Thunderbolt 4 cable. Each Mac runs half of every layer on its GPU and Neural Engine, and the two halves meet twice per layer over RDMA: during decode each exchange is 80 KiB in each direction and takes 19-23 µs. Against one Mac running the GPU+ANE hybrid with the same weights, draft model and prompts:

| Measure | One M6 | Two M6 | Speedup |
| --- | ---: | ---: | ---: |
| Cold prefill, 8K / 96K prompt | 575 / 354 tok/s | 1,166 / 807 tok/s | 2.03x / 2.28x |
| Decode, token-weighted, 2K-64K | 34.9-45.1 tok/s | 76.8-81.9 tok/s | 1.81-2.21x |
| Decode at 96K | 35.2 tok/s | 59.4 tok/s | 1.69x token-weighted, 1.96x per task |
| Fastest task (HumanEval 1 at 8K) | 55.8 tok/s | 117.6 tok/s | 2.11x |
| Memory at 96K | about 15-17 GiB on one Mac | 15.3-15.9 GiB + 13.1 GiB | |

**Research article:** [Two-Mac TP2 Inference on M6](docs/papers/tp2-two-mac/paper.md) covers the architecture, every optimization step with its measured effect, the Thunderbolt socket finding, the draft-model placement study, memory, limitations and next steps. Its appendices hold the build identifiers, the exact launch commands of the benchmarked runs and per-file checksums.

**Model:** [anemll/anemll-forge-qwen3.8-27B-TP2-C1](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1) holds `rank0/` for Mac 1, `rank1/` for Mac 2, the split draft model `drafter_tp2/`, `host/` files and the deployment manifest `tp2.yaml`. Tokenizer, config and embedding come from [anemll/anemll-forge-qwen3.8-27B-192K](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-192K).

### Requirements

- Two Apple M6 Macs and one Thunderbolt 4 cable. Tested on 32 GB + 24 GB; two 24 GB Macs are estimated to be enough at 96K of context (untested).
- macOS 27.3 build 26C5047e on both Macs. With the side-loaded RDMA drivers, Neural Engine calls hung on macOS 27.2, 27.2.1 and a 27.3 beta; run something on the ANE after every OS update.
- RDMA on Thunderbolt 4 through [Anemll/tb4-rdma-enabler](https://github.com/Anemll/tb4-rdma-enabler), our fork of [zhaofengli/tb4-rdma-enabler](https://github.com/zhaofengli/tb4-rdma-enabler) with an installer (`rdma-setup.sh`) and tested configurations. It needs SIP and kext-signing changes that weaken system security; read its warnings first. Apple supports RDMA over Thunderbolt only on Thunderbolt 5 Macs ([TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)).
- Mac 1 runs the API server and opens every connection (its firewall blocks inbound); Mac 2 runs a worker only.

### Workflow

1. **Enable RDMA** on both Macs with the fork's `rdma-setup.sh`, then check the link with `ibv_uc_pingpong` (the fork reports 5.41 µs at 128 B and 37.4 Gbit/s at 4 MB on these Macs).
2. **Get the model:** download the Hugging Face package above, or build it from the quantized weights with [`CONVERT_C1_TP2.md`](research/v8_prefill/pipe/tp2/CONVERT_C1_TP2.md) (export each Mac's ANE and GPU halves in parallel, build the draft model, verify the manifests).
3. **Build the binaries** `tp2_worker`, `tp2_rdma_helper` and `libtp2_fast_dispatch.dylib` straight to their final names (`CONVERT_C1_TP2.md`, step 4). Core AI keys its cache by program name, so a renamed binary fails to load.
4. **Launch:** [`docs/TP2_BENCHMARK_PLAYBOOK.md`](docs/TP2_BENCHMARK_PLAYBOOK.md), section 4, starts the workers on both Macs and then the API server with [`start_tp2_c1.sh`](research/v8_prefill/pipe/tp2/start_tp2_c1.sh) (`TP2_ONLY=1`, draft model on both GPUs). The first start compiles the ANE packages on each Mac.
5. **Use it:** the OpenAI-compatible API on `127.0.0.1:8765`, as with the one-Mac server.

Three processes cooperate: the API server (`v8_server.py`, Mac 1); one `tp2_worker` per Mac, which runs the Metal 4 GPU kernels and Core AI ANE programs and holds the model state; and one `tp2_rdma_helper` per Mac, which owns every socket and RDMA queue pair and talks to its worker only through shared memory. Keep networking in the helper: an idle Thunderbolt socket inside the worker process slowed its ANE calls by about 1.7x.

### Testing

- **Parity gate** ([`test_tp2_worker.py`](research/v8_prefill/pipe/tp2/test_tp2_worker.py), [`run_gate_64l_m6b.sh`](research/v8_prefill/pipe/tp2/run_gate_64l_m6b.sh), [`prep_parity_prompts.py`](research/v8_prefill/pipe/tp2/prep_parity_prompts.py)): two-Mac outputs against the live one-Mac server, both teacher-forced top-token agreement and free-running replies. On the earlier adapter build, two Macs matched the one-Mac server at 248 of 253 positions (98.02%), where a second one-Mac build matched at 247 (97.63%).
- **Smoke test after every server change:** short temperature-0 tasks with a reply checksum, compared with the last known-good value.
- **Benchmark** ([playbook](docs/TP2_BENCHMARK_PLAYBOOK.md), section 5): pass A runs 9 tasks at 2K-96K with thinking off, pass B runs 3 tasks at 2K-32K with thinking on, and cold-prefill rates come from the server log. The full run takes about 6 minutes; `--rungs 2k` or `--rungs 2k,32k` gives a 35-90 s smoke run. The [benchmark runner](https://github.com/Anemll/anemll-forge/blob/RDMA/research/v8_prefill/bench_tree/tree_bench.py) and [prompt set](https://github.com/Anemll/anemll-forge/blob/RDMA/research/v8_prefill/bench_tree/realistic_v1.json) are on branch `RDMA`; the reference results are in [`docs/papers/tp2-two-mac/data/`](docs/papers/tp2-two-mac/data/) as CSV.
- **Profiling:** `TP2_PROFILE=2` and `TP2_DRAFT_PROF=1` print per-pass GPU, ANE, RDMA-wait and CPU times. Raw logs and their analysis: [`research/v8_prefill/results/28nov/tp2_bw_mem/`](research/v8_prefill/results/28nov/tp2_bw_mem/) and [`tp2_drafter/`](research/v8_prefill/results/28nov/tp2_drafter/).
- **Live-system rule:** a test window starts only when port 8765 has no open connection or recent request, takes both locks (`8765`, `m6b-ane`), and restores and smoke-tests the served build when it ends.

### Known gaps

- The launcher of the served build (`start_workers.sh` and `stop_workers.sh` in the deploy folder) is not committed yet. [`start_tp2_workers.sh`](research/v8_prefill/pipe/tp2/start_tp2_workers.sh) in this branch is the earlier decode-only launcher with older model paths; the playbook gives the served launch settings.
- No automatic fallback: if a worker dies, requests fail until the build is restarted.
- The benchmark runner and prompt set live on branch `RDMA`, not this branch. The raw outputs of the 27 Nov reference run were not archived; the CSVs in `docs/papers/tp2-two-mac/data/` come from the playbook's recorded tables.
- The Thunderbolt 4 RDMA drivers are outside Apple's supported configuration.

## Continuous batching on Two-Mac TP2 (`C=1..4`), branch `continous-batching`

Extends the Two-Mac TP2 server to serve up to **4 concurrent coding agents (`max_batch=4`)** across two M6 Mac minis (32 GB Rank 0 + 24 GB Rank 1) sharing a dynamic **`229,376`-token** INT8 KV pool (`8K / 16K / 24K / 32K / 48K / 64K / 80K / 96K` per-slot ladder). **Uses the exact [`anemll/anemll-forge-qwen3.8-27B-TP2-C1`](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-TP2-C1) weights and Core AI `.aimodel` packages as-is** (`VERIFY_BATCH4` runs `T=32` in Metal 4 and reuses `head_T16`/`head_T8` and `ffn8_pf`); [`start_tp2_batch.sh`](research/v8_prefill/pipe/tp2/start_tp2_batch.sh) rebuilds `tp2_worker`, `tp2_rdma_helper`, and syncs `tp2_mix_v2.metal` on both Macs automatically. *(The separate `build_dec_batch_all.sh` scripts on this branch are for single-Mac `dec_batch` only and are not used by Two-Mac TP2.)*

### Measured performance (two M6 Mac minis, `TP2_PF_Q6=1`, `TP2_PROFILE=0`, settled `smc_pstr` dual-Mac wall + SoC power)

| Workload | Measured throughput / latency | Dual-Mac power (`m6 + m6b`) / notes |
| --- | ---: | --- |
| **Idle (models + 4 slots loaded)** | `0 tok/s` | **7.0 W** wall (`4.4 + 2.6 W`), **2.6 W** SoC (`1.6 + 1.0 W`) |
| **C=1 steady decode** (`2,400` tok, 30 s settled) | **81.3 tok/s** (`5.96 tok/call`; bursts to **93.1 tok/s**) | **85.8 W avg / 87.5 W peak** wall (`44.3 + 41.5 W`), **62.3 W** SoC (**0.95 tok/s/W**) |
| **C=4 steady decode** (`4 × 1,600` tok, 40 s settled) | **186.1 tok/s avg / 225.1 tok/s peak** (`~46.5 tok/s`/slot) | **93.5 W avg / 95.2 W peak** wall (`48.1 + 45.4 W`), **67.5 W** SoC (**1.99 avg / 2.41 peak tok/s/W**) |
| **C=4 long-context Pi coding** (`161K–191K` active KV) | **113.5–142.6 tok/s** aggregate (`23–51 tok/s`/slot) | **96.1 W** wall (`50.1 + 46.0 W`), **74.8 W** SoC (**1.18–1.48 tok/s/W**); KV-read bound |
| **4× concurrent cold prefill** (`4 × ~19K = 75.7K` tok, 66 s settled) | **1,143 tok/s** sustained (chunks up to **1,331 tok/s**; `51.4K` prompt **953 tok/s**) | **112.0 W avg / 122.5 W peak** wall (`56.6 + 55.3 W`), **81.3 W avg / 94.8 W peak** SoC (**10.2 pf tok/s/W**); Q6 prefill RDMA |
| **Mixed streaming smoothness** (`3` decoders + `6.3K` cold prefill) | **87–93 ms** p95 gap, **318–322 ms** max gap | Layer-sliced `pf2048` (`4×16L`) at **1,111–1,120 tok/s** (down from `1.15–3.14 s` stalls) |
| **Cross-slot `sys_static` GPU clone** (`3.6K` / `5.9K` tok) | **3.3–5.1 ms** / **13.2–13.8 ms** | Local GPU KV+GDN clone across distinct Pi `<cwd>` sessions (vs `3.9–5.5 s` cold prefill) |
| **12-min live 4-agent Pi soak** (`32` turns, `32,663` gen tok) | **32/32 `stop`**, **84.1%** prompt cache hit, **0.29 s** median follow-up prefill | `0` warnings/errors, `0` warm-slot pool evictions (`81,920` KV tok reclaimed via cold-reset shrink) |

### Key mechanisms

- **True batched verify & GPU drafting:** `B=1` runs single-slot `T=8/T=16`; `B=2` runs `VERIFY_BATCH2` (`2 × T=8 = T=16`) + `DRAFT_BATCH`; `B=3..4` runs single-pass `VERIFY_BATCH4` (`4 × T=8 = T=32`) + batched 5-layer Metal 4 GPU DFlash2 drafting with RDMA top-K sampling and block-32 Q6 RDMA (`TP2_RDMA_Q8=2`, `TP2_PF_Q6=1`).
- **Layer-sliced prefill micro-preemption (`TP2_PF_SLICE=1`):** slices `TP2_OP_PREFILL2048` across contiguous transformer layer groups (`16L` for `1024`-tok chunks, `8L` for `2048`-tok chunks) while decoders are active. Because `x512` and `P512` are isolated from decode, active agents decode between every `~230–285 ms` micro-slice with no prefill throughput loss; uncontended prefills run full 64-layer `4096`-tok chunks.
- **Fair scheduling & fast-join:** adaptive `(n_pf, n_dec)` prefill duty (`clamp(n_pf / (n_pf + 1.5 * n_dec), 0.20, 0.70)`) plus a `<= 512`-tok fast-join tier lets follow-up tool turns enter batched decode in `< 0.5 s` ahead of multi-thousand-token cold prefills.
- **Prefix sharing & dynamic KV hygiene:** an 8-entry GPU `g_sys_snaps` LRU bank and static system-prefix detection (`<cwd>`, date/env markers) share Pi's static system prompt across sessions; oversized slots shrink on cold/post-compaction reset (`80K → 32K/48K`) and under pool pressure before any warm slot is evicted; Pi compaction summary requests release KV immediately on finish.

### Launch, multi-agent Pi tools, and tests

```sh
# Build and start Rank 1 (m6b), Rank 0 (m6), and the C=1..4 API server (default 0.0.0.0:8765 for LAN clients)
zsh research/v8_prefill/pipe/tp2/start_tp2_batch.sh

# Stop workers and server on both Macs
zsh research/v8_prefill/pipe/tp2/start_tp2_batch.sh --stop
```

Key environment overrides for [`start_tp2_batch.sh`](research/v8_prefill/pipe/tp2/start_tp2_batch.sh): `BIND_HOST` (`0.0.0.0`), `PORT` (`8765`), `SLOTS` (`4`), `LMAX` (`98304`), `KV_POOL` (`229376`), `PREFILL_CHUNK` (`2048`), `PREFILL_DUTY` (`0.4`), `TP2_PF_Q6` (`1`), `TP2_PF_SLICE` (`1`).

Multi-agent Pi tooling is included under [`examples/pi/`](examples/pi/):

- **Live throughput & cluster power statusline (`/tps`, `/tps watch`):** [`examples/pi/extensions/live-throughput-status.ts`](examples/pi/extensions/live-throughput-status.ts) — polls `/health` for per-slot/aggregate batch TPS, prefill progress, KV pool occupancy, and two-Mac watts.
- **Parallel subagent CLI & log viewer:** [`examples/pi/bin/pi-sub`](examples/pi/bin/pi-sub), [`examples/pi/bin/pi-sub-tail`](examples/pi/bin/pi-sub-tail), opt-in subagent extension ([`examples/pi/opt-in/subagent/`](examples/pi/opt-in/subagent/)), and agent definitions ([`examples/pi/agents/`](examples/pi/agents/)).

Unit tests:

```sh
.venv/bin/python -m unittest discover -s tests -p "test_continuous_batching.py" -v
node --experimental-strip-types --test examples/pi/extensions/tests/live-throughput-status.test.ts
```

## Hardware and software

- **M6 is the main development and performance target.** M5, M5 Pro, and M5 Max are also supported; expect roughly half the M6 throughput (about 2× slower) for comparable ANE workloads. This is approximate guidance, not a matched benchmark across every chip and context size. The release 0.2.1 long-context packages (192K) are M6 only for now.
- **macOS 27 with a compatible Xcode 27 / Core AI SDK.** The bridge was checked with Apple Swift 6.4. Older macOS/SDK versions without `CoreAI` cannot build this runtime.
- **Python 3.11** for inference; **Node.js 22.19 or newer** and npm for optional Pi coding sessions.
- **32 GB or more unified memory is recommended.** Start with 16K context. The paired bundle is approximately 16 GB; allow additional disk space for downloads and compilation caches (11–14 GB was observed for a cold target compilation).

The first start of a model on a given macOS build compiles every package for the ANE once (about 20 to 25 minutes for the full target on M6); later starts load from the cache in seconds. Startup prints `[ANE compile]` lines: how many packages still need compiling, an estimate, per-package progress with the time left, and build options that compile faster ([measured times and a sample readout](docs/SERVER.md#first-start-compile-time-and-readout)). Stopping is safe at any point (Ctrl-C, or `scripts/qwen38_server.sh stop`): finished packages stay cached and the next start resumes. To compile ahead without starting the server, run `python forge.py compile --build "$FORGE_BUNDLE/coreai"` with the same Python as the server (the cache is keyed by macOS build and Python: its bundle identifier, such as `org.python.python` for Homebrew's framework Python, else its executable name); add `--force` to drop that Python's cached specializations of the build and recompile every package. If a load crashes on a cached package, `forge.py compile` and `forge.py serve` purge that package and retry once. M5-family users should read the [cold-compilation issue and cache pre-warming workaround](docs/SESSION_LESSONS.md#release-preparation-diagnostic-m5m5-max-cold-compile-crash-bonded-vs-non-bonded-september-29) if the compiler reports a topological-sort failure. The runtime selects the ANE bonded compile mode by SoC generation: `1` on the M5 family (H17) and `2` on M6 and newer (H18+); pre-M5 chips are unsupported and fail before loading. An explicit `MPSGRAPH_ANE_BONDED_COMPILE_MODE` still overrides the policy, and startup and `/health` report the effective mode. See the [ANE compile mode policy](docs/ANE_COMPILE_MODE_POLICY.md). **On M6, install the ANE startup guard once:** mode 2 packages are bonded-only, and the first bonded-only request after a reboot can hang the Neural Engine (about 100 s, then a kernel retry loop that only a reboot clears). Before the first mode 2 load of each boot, the server, `forge.py compile` and the drafter run [ane-bonded-guard](https://github.com/Anemll/ane-bonded-guard), which warms the ANE load balancer up and checks a bonded-only probe (about 2 s on the M6 once its test models are compiled, once per boot; later starts read its marker), and they refuse to load if it fails. Install: `git clone https://github.com/Anemll/ane-bonded-guard ~/.anemll-forge/ane-bonded-guard && make -C ~/.anemll-forge/ane-bonded-guard` (or set `ANE_BONDED_GUARD` to a checkout; `ANE_BONDED_WARMUP=0` skips it at your own risk). Its two small test models are built once with `coremltools` and `coreai_torch` (`ANE_BONDED_GUARD_PYTHON` names a Python that has them). [Environment details](docs/ENVIRONMENT.md) distinguish prepared-bundle inference from the separate conversion toolchain.

## 1. Set up the inference environment

Install Python 3.11 and the compatible Xcode toolchain, then run:

```sh
git clone https://github.com/Anemll/anemll-forge.git
cd anemll-forge

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-inference.txt

python forge.py doctor
xcrun swiftc --version
bash coreai/swift_bridge/build.sh
```

The requirements file provides starting version pins for inference from prepared assets. Inference runs through the Core AI Swift bridge; the requirements also include `coreai-core` (Core AI's Python authoring package), which an M5 uses once to extract its function set from the M6/M5 packages ([below](#8-bit-attention-for-m6-and-m5-in-one-download-research-build)). Conversion and quantization have additional dependencies, including research patches described in [ENVIRONMENT.md](docs/ENVIRONMENT.md). An import check is not full-model or clean-environment validation; see [validation records](docs/VALIDATION.md).

## 2. Download the model and drafter

Model files: **[anemll/anemll-forge-qwen3.8-27B](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main)** — [Core AI target](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main/coreai), [DFlash2 drafter](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main/drafter), and [tokenizer/config/embeddings](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/main/model).

**Model update (10 October 2026, release 0.2):** the published target packages use three-bit MLP weights and online token-mixer rotations fitted with GPTQ and QAT, with the faster ANE graph, transposed FP16 keys and INT8 values. The matching output head and DFlash2 package were also rebuilt; download the complete pair into a new directory. Both M6 and M5 function sets ship in the bundle. Prepared context entries are **8K, 16K, 32K, 48K and 64K**. The first start compiles the new packages once. The server startup line and `/health` report the loaded release, graph and cache format. The [4 October revision `1192a9c`](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/1192a9c83d1b3e7ad76602ed6ec6d05e6852cad2) retains release 0.1 weights; the older [`cd7dfc6`](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B/tree/cd7dfc605ccad091b961f7788939c30d01c3793e) has selectable FP16/V8 packages with the earlier graph.

Use the helper to download the complete matching pair and verify its file inventory:

```sh
export FORGE_BUNDLE="$HOME/Models/anemll-forge-qwen3.8-27B"

python forge.py download \
  --repo anemll/anemll-forge-qwen3.8-27B \
  --revision main --runtime coreai --output "$FORGE_BUNDLE"

python forge.py quick-test \
  --bundle "$FORGE_BUNDLE" --runtime coreai --check-only
```

The helper resolves `main` to a Hub commit, downloads the target, drafter, tokenizer/config, embeddings, and license/provenance documents, and verifies hashes. Use a full Hub commit instead of `main` for reproducible runs. If access requires authentication, use `hf auth login` with your own account. Keep the bundle layout intact; original BF16 weights and Core ML model packages are unnecessary for this inference path. See the [download and bundle guide](docs/HUGGING_FACE.md).

When upgrading an existing download, choose a **new output directory**, for example `export FORGE_BUNDLE="$HOME/Models/anemll-forge-qwen3.8-27B-v8"`, before running the download and quick-test commands. The helper rejects an output directory containing a different release inventory. A runtime flag cannot add V8 inputs to an older FP16-only model package.

### Check an installed bundle for updates

```sh
python scripts/check_update_model.py --bundle "$FORGE_BUNDLE"
```

This fetches only the latest release inventory, compares model, tokenizer and matching drafter hashes, and reports whether model files or only release metadata changed. It prints a download command pinned to the checked Hub commit with a new output directory. It does not replace the installed model or restart the server. `--bundle` defaults to `FORGE_BUNDLE`, then `~/Models/anemll-forge-qwen3.8-27B`; `--repo` and `--revision` select another repository or release. Add `--json` for scripts: completed checks exit 0, and failed checks exit 1. This is an inventory comparison; use `forge.py quick-test --check-only` to verify local file integrity. After downloading, test the new bundle, stop the server, and switch `FORGE_BUNDLE` to the new directory before restarting.

### Long context (release 0.2.1, M6)

For contexts above 64K, use the 192K packages of release 0.2.1 (same weights, M6 only). They live in their own repository with their own layout, so download them with `hf` (installed with `huggingface_hub`) rather than `forge.py download`. Then compile for the context you need and start with the same `CTX`: `--ctx` compiles only the entries up to that cap, so a quick 16K test compiles in about 9 minutes instead of 2 h 11 min for all entries up to 192K.

```sh
export FORGE_192K="$HOME/Models/anemll-forge-qwen3.8-27B-192K"
hf download anemll/anemll-forge-qwen3.8-27B-192K \
  --local-dir "$FORGE_192K" --exclude "drafter/gu2a3/*"

# once per cap and macOS version (Ctrl-C keeps finished packages; rerun to resume)
python forge.py compile --ctx 16K --build "$FORGE_192K/coreai/m6-192k" \
  --draft "$FORGE_192K/drafter/all3/dflash2_lut4_gptq_nohead.aimodel"

MODEL="$FORGE_192K/model" BUILD="$FORGE_192K/coreai/m6-192k" \
DRAFT="$FORGE_192K/drafter/all3/dflash2_lut4_gptq_nohead.aimodel" \
DRAFTER="$FORGE_192K/drafter/all3" \
CTX=16K bash scripts/qwen38_server.sh start
```

For longer contexts, use `--ctx 64K`, `96K`, `128K` or `192K` with the same `CTX`; 128K is the comfortable maximum on a 32 GB Mac. Each cap is a one-time compile and about 10 GB more disk in `~/.anemll-forge/builds/`; without a capped build for its `CTX`, the server uses the full download and compiles every entry on its first start. Start the server with the same Python that compiled (the compile cache is per Python executable). Up to 64K, the release 0.2 bundle above is faster and also runs on the M5 family. Why per-context builds, memory, speed per context and drafter choice: [release 0.2.1 notes](docs/RELEASE_NOTES_v0.2.1.md).

## 3. Run a quick inference test

Before starting a persistent server, test the target/drafter pair:

```sh
python forge.py quick-test \
  --bundle "$FORGE_BUNDLE" --runtime coreai --ctx 16384 \
  --prompt "The capital of France is" --tokens 16 \
  --report "$HOME/forge-smoke-report.json"
```

This loads both models and exercises speculative propose/verify/accept generation. The integrity-only check above does not run inference. A successful short smoke test checks basic execution; it does not establish sustained throughput or model quality.

## 4. Start the server and test the API

```sh
python forge.py serve --runtime coreai \
  --model "$FORGE_BUNDLE/model" --build "$FORGE_BUNDLE/coreai" \
  --ctx 16384 --host 127.0.0.1 --port 8765
```

The server discovers the matching sibling `drafter/` and enables DFlash2 by default. `--build` names the build directory; it does not rebuild anything. To force a fresh ANE compile of every target and drafter package (for example after changing the compile mode, or when a cached package misbehaves), recompile first, then start the server as above:

```sh
python forge.py compile --build "$FORGE_BUNDLE/coreai" --force
```

Wait for the serving message, then test from another terminal:

```sh
curl --fail http://127.0.0.1:8765/health
curl --fail http://127.0.0.1:8765/v1/models
curl --fail http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-27b-ane","messages":[{"role":"user","content":"Explain vector quantization in one sentence."}],"max_tokens":64,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}'
```

Main startup options ([all options, defaults and request fields](docs/SERVER.md)):

| Option | `forge.py serve` | Wrapper variable | Default |
| --- | --- | --- | --- |
| Context cap (an entry in the build's manifest) | `--ctx` | `CTX` | `16384` |
| KV cache format | `--kv-cache-dtype` | `KV_CACHE_DTYPE` | `auto` (the build's default) |
| Speculative drafter | `--draft PATH`, or `--plain` to disable | `DRAFT` | the bundle's `drafter/` |
| Listen address and port | `--host`, `--port` | `BIND_HOST`, `PORT` | `127.0.0.1`, `8765` |
| Thinking for Pi's compaction (context-summary) requests | `--summary-think` keeps the client's setting | `SUMMARY_THINK=1` | off ([why](#pi-compaction-runs-without-thinking)) |

Requests choose their generation settings. Defaults: thinking off (`chat_template_kwargs.enable_thinking`); temperature 0.7, top_p 0.8, top_k 20 without thinking and 1.0, 0.95, 20 with it, following the Qwen3.8 model card; `max_tokens` 4096; `presence_penalty` 0. Speculative decoding keeps the target's sampling distribution. The card's `presence_penalty` 1.5 for non-thinking chat penalizes every repeated token and is usually unhelpful for code ([DFlash2 sampling plan](docs/research/DFLASH2_SAMPLING_PLAN.md)). Server-wide defaults such as `--think`, `--max-tokens` and `--presence` are flags of `scripts/qwen38_server.py`, not of `forge.py serve`; see [changing a server-wide default](docs/SERVER.md#changing-a-server-wide-default).

The API supports chat completions, streaming, and tool calls. It has no authentication and defaults to loopback. Use one inference client at a time; run the standalone smoke test before the server, rather than concurrently with it. Stop with Ctrl-C. `--plain` is a slower target-only diagnostic; it is not the recommended coding-session configuration.

`--ctx` limits the available fixed-shape context ladder. The runtime selects larger prepared ANE entries as needed, resizes and copies the cached KV prefix, and preserves recurrent state. See [speculative decoding and context expansion](docs/SPECULATIVE_DECODING.md#how-ane-context-expansion-is-implemented) for capacity, memory, and compilation costs.

### Optional wrapper and larger contexts

`scripts/qwen38_server.sh` wraps the same `forge.py serve` command with `start`, `stop`, `restart`, `status`, `check`, and `log` subcommands. Before loading models or stopping a server for restart, it validates the checkpoint, context, and target/drafter pairing and checks that the Swift bridge library exists, can load, and has the expected ABI. If the bridge check fails, run `bash coreai/swift_bridge/build.sh` from this checkout. The release server requires the Swift bridge for the target and drafter.

The wrapper reads `FORGE_BUNDLE` (default `~/Models/anemll-forge-qwen3.8-27B`), `MODEL`/`BUILD`, `CTX` (a number or a size such as `16K`, `64K` or, with the release 0.2.1 packages, `128K`), `KV_CACHE_DTYPE`, `PORT`, `BIND_HOST`, `DRAFT`/`DRAFTER`, `PY`, `LOG`/`PIDFILE`, `PI_SYNC`/`PI_DIR` and `START_WAIT_S` from the environment ([defaults](docs/SERVER.md#startup-options)):

```sh
scripts/qwen38_server.sh start              # CTX defaults to 16384
CTX=64K scripts/qwen38_server.sh restart    # grow the ladder up to the 64K entry
scripts/qwen38_server.sh status             # pid + /health
scripts/qwen38_server.sh log                # follow the server log
```

Startup prints the loaded graph (`target graph: GDN_FAST=… ATT_BLOCK=… | build <path>`) and the KV format, then reports completed target chunks and elapsed time. On a first start it also shows every `[ANE compile]` line: packages still to compile, the estimate, per-package progress and time left, and options that compile faster. The wrapper keeps watching until the server is serving (`START_WAIT_S`, default 7200 seconds). Ctrl-C only stops watching: the server keeps starting in the background, already compiled packages stay cached, and a later `start` resumes the compile. Use `status` and `log` to check readiness, then sync the Pi profile with the command below if needed. `python forge.py compile --build "$BUILD"` compiles a build without starting the server; add `--force` to recompile every package.

The wrapper manages only verified processes recorded in its PID file and their matching server children. Separate instances need distinct ports and `ANEMLL_FORGE_STATE` directories (or `PIDFILE`/`LOG` paths). Stop a foreground `forge.py serve` session with Ctrl-C. `restart` keeps the previous log as `<log>.prev`.

The prepared manifest advertises 8K–64K entries; the largest usable capacity is 65,472 rows. A 64K session used roughly 25 GB for the target plus drafter in the recorded M6 experiments; validate memory on your setup and run the smoke test before starting a persistent server.

### INT8 V cache and FP16 fallback

The Core AI server supports **FP16 K with INT8 V** through `--kv-cache-dtype v8`, or `KV_CACHE_DTYPE=v8` in the wrapper. This requires target packages exported with V8 inputs and token/head scales; older FP16-only bundles cannot be switched by a runtime flag. `auto` (default) reads the selected build's manifest, while explicit `fp16` or `v8` rejects a mismatched build before loading or stopping a server. `/health` reports the active cache format. V8 remains a research option with bounded quality validation.

A plain conversion from this branch now produces V8-only packages (`_kvv8`). A `--kv-cache-dtype both` conversion contains both formats in shared-weight packages and defaults to V8; it compiles about 1.5 times longer on first start. The server's `auto` mode follows the manifest's declared default, so no precision override is needed for a new V8-default build. Select `fp16` or `v8` explicitly at startup using the same `BUILD` path; conversion can retain an FP16 default with `--kv-cache-default fp16`. Existing FP16-only bundles remain compatible. Changing formats requires a restart with an empty cache; existing prompt values are never reinterpreted in a different format.

```sh
# With the updated selectable bundle, auto uses its V8 default.
CTX=64K scripts/qwen38_server.sh restart
curl --fail http://127.0.0.1:8765/health  # kv_cache_dtype should be "v8"

# Select the FP16-cache baseline from the same bundle.
KV_CACHE_DTYPE=fp16 CTX=64K scripts/qwen38_server.sh restart
```

For a separately converted target, set `BUILD="$V8_BUILD"` and `DRAFT="$FORGE_BUNDLE/drafter/dflash2_lut4_gptq.aimodel"`. The matching tokenizer/model assets and drafter are still required.

Prefill, decode and DFlash2 verification emit FP16 new rows. The host compresses only committed V rows; keys stay FP16. Growth copies V codes and their scales together, and restore uses the same position masks and recurrent-state snapshots. Paired full-server prefill and three-repeat decode measurements completed at 8K, 16K, 32K, 48K and 64K on M6. On one synthetic workload, observed decode throughput changes ranged from −3.1% at 8K to +23.9% at 64K, including speculative acceptance differences. Compiled-model KL-512 was nearly unchanged on a short 64-sequence trace; long-context quality remains unmeasured. See [V8 conversion, measured throughput and validation](docs/KV_CACHE_V8.md).

### Faster ANE graph (conversion default)

Two exact graph changes make the target faster on the M6 ANE without changing weights, cache formats or the runtime. `GDN_FAST=1` rewrites the Gated DeltaNet core: a closed-form triangular solve for the chunkwise delta rule's UT transform (background: [DeltaNet Explained, Part II](https://sustcsonglin.github.io/blog/2024/deltanet-2/)), a native depthwise conv1d and one fewer state matmul per prefill sub-chunk. `ATT_BLOCK=2048` / `ATT_BLOCK_PREFILL=4096` compute attention over the KV history in narrower tiles. Both are the converter defaults, together with a V8-only cache, and the published packages use them since revision `1192a9c`; `GDN_FAST=0 ATT_BLOCK=16384` rebuilds the release graph.

Measured on M6 against the release graph (complete target and head, V8 cache):

| Context entry | Verify call | 64-row prefill call |
| --- | --- | --- |
| 8K | 113.1 → 91.5 ms (−19%) | 284.5 → 202.8 ms (−29%) |
| 32K | 144.8 → 108.1 ms (−25%) | 412.6 → 285.1 ms (−31%) |
| 64K | 190.3 → 131.5 ms (−31%) | 603.4 → 394.1 ms (−35%) |

With DFlash2, server cold prefill was 26 to 41% faster and decode 21 to 25% faster at 32K to 64K on a synthetic coding workload (measured on a two-format build with the same changes; the default build's per-call times are lower still). Compiled KL-512 against BF16 is unchanged (mean 0.18427 → 0.18417), and a 64K long-context check matches the release graph (perplexity 5.0686 → 5.0673). The first start compiles in about 23 minutes, like the release graph. Check what a server loaded with its startup line or `curl -s localhost:8765/health` (`target_graph`). Details, method and limits: [M6 compute acceleration](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md). An 8-row verifier remains the fastest end to end ([verifier block length](docs/verifier_len.md)).

### 8-bit attention for M6 and M5 in one download (research build)

The published packages run most of the attention in 8-bit. **C2T** (M6) computes the
scores in INT8 and the softmax probabilities, softmax sum and PV probabilities in FP8 (attention activations at run time; the model
weights are the same in every build), and stores the key cache transposed
(head dimension x token) so the ANE no longer transposes every key tile before QK. Its conversion settings are
`ATT_INT8MM=s8,s8b,sm8,pvf8`, `ATT_S8_UNIT=ATT_S8B_UNIT=0.25` and `KV_KEYS_T=1`; quality matches the V8 build
(KL-512 against BF16 0.1838 against 0.1842; 64K perplexity 5.0685 against 5.0673). Whole server on M6 against
[Splash](https://github.com/incoai/splash) on the GPU (UD-IQ3_XXS GGUF), same benchmark, whole-machine power:

| Context | Prefill tok/s, C2T / Splash | Decode tok/s, C2T / Splash | Energy per prompt token | Energy per generated token |
| --- | --- | --- | --- | --- |
| 8K | 306 / 311 | 60.8 / 54.2 | 31% less | 47% less |
| 32K | 275 / 272 | 54.5 / 52.0 | 29% less | 42% less |
| 64K | 237 / 231 | 47.9 / 48.7 | 33% less | 41% less |

These runs used the first release's weights, and Splash's model file was closer to BF16 on the same KL-512 (0.163 against 0.184).
Release 0.2's weights reverse that (0.052 against 0.163) at prefill within 2 to 3% of these numbers. Details: [M6 compute acceleration](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md).

**M5.** The M5 ANE compiler does not support FP8: C2T's attention fails to compile there and Core AI runs the chunk
on the GPU at about 2 s per call. The M5 instead runs C2T with FP16 in place of FP8 (INT8 scores and transposed keys
kept), which compiles for the ANE and is faster than today's V8 on an M5 Max (prefill +1.2% at 8K to +7.4% at 64K,
decode +3.7 to +8.2%). Both function sets ship in **one package**: exporting with `ATT_INT8MM_M5=s8,s8b` adds an M5
copy of every entry that shares the weights, so the download does not grow. Core AI compiles a package as a whole and
an FP8 function would fail the whole M5 compile, so on first start an M5 derives its own build once: every chunk with
only its M5 functions, written to `$ANEMLL_FORGE_STATE/builds/` (the download is not modified; about 20 s for the
16 chunks on an M5 Max, and one more copy of the chunks, about 10 GB, on disk), then compiled as usual. Deriving needs
the Core AI authoring package `coreai-core`, included in `requirements-inference.txt`. The M6 uses the package as it is. The startup
line names the attention the loaded build uses, for example
`8-bit attention: INT8 scores (step 1/4), FP8 softmax (...), FP8 PV probabilities` on M6 and `INT8 scores (step 1/4)` on M5.

### Pi compaction runs without thinking

When a Pi session nears its context limit, Pi sends a separate request that summarizes the conversation, with the
session's thinking level. With thinking on, the model first reasons for thousands of tokens (about 5,900 in one
recorded session: 3.5 minutes on M6) before it writes the summary, and the summary request discards the server's
cached prompt, so the session waits for a cold prefill plus the reasoning. The server now recognizes these requests by
Pi's fixed summarizer system prompt and runs them **without thinking**, with the non-thinking sampling defaults. On
Pi's own request for a 27.9K-token session (M6, C2): 260 s with thinking against 181 s without, both summaries with
Pi's full section layout. Without thinking the model tends to keep more detail: in one long session the updated
summary ran to 14.7K tokens (422 s), so the next compaction comes sooner. The log shows
`thinking off (context-summary request; --summary-think keeps thinking)` for each such request; `--summary-think`
(wrapper: `SUMMARY_THINK=1`) restores the client's setting.

## 5. Apply the Pi configuration patches

The supplied Pi changes configure the local provider, Qwen thinking/tool replay, sampling, and 16K context compaction. **Pi 0.87.1 already supports these settings; no Pi source-code patch is required for this version.** Install that version into a dedicated directory:

```sh
export FORGE_PI_ROOT="$HOME/.local/share/anemll-forge/pi"
npm install --prefix "$FORGE_PI_ROOT" @earendil-works/pi-coding-agent@0.87.1
export PATH="$FORGE_PI_ROOT/node_modules/.bin:$PATH"
export PI_MODULES="$FORGE_PI_ROOT/node_modules"

node examples/pi/validate_pi.mjs
```

Apply the supplied configuration to a new profile. `mkdir` intentionally fails if that profile already exists; choose a new directory or merge changes into an existing profile yourself:

```sh
export PI_CODING_AGENT_DIR="$HOME/.pi-forge"
mkdir "$PI_CODING_AGENT_DIR"
cp examples/pi/models.json examples/pi/settings.json "$PI_CODING_AGENT_DIR/"
export PI_LIVE_THROUGHPUT_DIR="$PI_CODING_AGENT_DIR"

pi --offline --list-models qwen38
```

If the server runs with a larger `--ctx`, update the declared window and compaction point so Pi sends at most what fits. `scripts/qwen38_pi_config.py` edits only the `ane-qwen38/qwen38-27b-ane` entry of a profile (backing up the previous files as `*.prev-qwen38`):

```sh
python scripts/qwen38_pi_config.py --ctx 65536 --pi-dir "$PI_CODING_AGENT_DIR" --build coreai
```

`--pi-dir` defaults to `~/.pi/agent`. The helper accepts the prepared 8K/16K/24K/32K/48K/64K windows, validates both profile files before writing, preserves unrelated settings, and uses atomic file replacements with backups and rollback on write failure. It sets `contextWindow`, `maxTokens` (`clamp(ctx/4, 2048, 16384)`) and the per-model compaction override (`reserveTokens`, `keepRecentTokens`). Reopen `/model` in Pi to reload models.json, and restart Pi after changing compaction settings. `scripts/qwen38_server.sh` runs this sync after startup reaches the serving message unless `PI_SYNC=0`.

With the server running, enter the project you want Pi to edit and start a fresh session:

```sh
cd /path/to/your/coding-project
pi --offline --provider ane-qwen38 --model qwen38-27b-ane --thinking off
```

Start with a small edit and check its diff/tests. The profile declares **16,384 total context tokens and up to 4,096 output tokens**; instructions, tools, retained reasoning, and output share that context. Use low thinking when needed. See [Pi setup, thinking budgets, and compaction](docs/PI_CODING.md), including the optional live throughput extension. `--offline` disables Pi startup network operations, not requests to the local server or network access by coding tools.

For Droid, see the [ANE Qwen reasoning configuration example](docs/DROID_CODING.md). Its fixed High preset targets a 64K server and must be merged with existing Droid settings.

## Rebuild the Core AI packages from the quantized weights

The quantized export behind the published packages is on Hugging Face: **[anemll/anemll-quantized-qwen3.8-27b-for-CoreAI](https://huggingface.co/anemll/anemll-quantized-qwen3.8-27b-for-CoreAI)** (18 GB). It holds the quantized `mix25in_mixr_lr64mix` layers and LM head and the quantized DFlash2 drafter, plus the small BF16 tensors, configuration and tokenizer the converter also reads, so a rebuild of the target and the drafter needs neither original checkpoint (52 GB and 3.6 GB). The drafter derives from [ProCreations/Ternary-Bonsai-2-27B-DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2); that repository's card credits it and its upstream donors. Its [EXPORT.md](release/huggingface-export/EXPORT.md) gives the conversion environment (`requirements-conversion.txt`), the export command for the published packages and variants, and a check that the converter receives the published weights exactly (`scripts/qwen38_weights_digest.py`, `--drafter` for the drafter). `scripts/qwen38_small_checkpoint.py` extracts those small tensors from an original checkpoint.

## Research, evaluation, and limitations

The repository includes mixed-bit GPTQ, scalar/vector LUT quantization, per-channel scaling, online rotations, low-rank corrections, calibration and KL evaluation, Core ML/Core AI conversion, and the speculative runtime. It also preserves failed experiments and compiler/ANE findings from the original research, with source provenance recorded in [docs/provenance.json](docs/provenance.json).

KL divergence is the current distributional-fidelity evaluation; it does not establish coding or reasoning capability. An [M6 NIAH retrieval pilot](docs/research/NIAH_PILOT_2026-10-03.md) passed exact match at four paired FP16-KV/V8 placements, but has one trial per case and is not an official RULER score. M6 full-server prefill and decode measurements for the V8 option are recorded in the [KV-cache quantization research report](docs/research/KV_CACHE_QUANTIZATION_2026-10-02.md), and those for the faster graph in the [M6 compute acceleration report](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md), including context sizes, sampling, acceptance, timing boundaries and validation limits. Historical measurements are labeled separately from downloaded-release validation. Treat this as research software and review the documented numerical, placement, compilation, and memory limitations.

- [Quantization overview and implementation](docs/QUANTIZATION.md)
- [Quantization → conversion → inference workflows](docs/WORKFLOW.md)
- [DFlash2 integration and correctness](docs/SPECULATIVE_DECODING.md)
- [V8 cache setup and conversion](docs/KV_CACHE_V8.md) and [KV-cache quantization research trace](docs/research/KV_CACHE_QUANTIZATION_2026-10-02.md)
- [M6 compute acceleration](docs/research/M6_COMPUTE_ACCELERATION_2026-10-03.md) (faster DeltaNet and attention graph, compile cost), [verifier block length](docs/verifier_len.md) and the [DFlash2 sampling plan](docs/research/DFLASH2_SAMPLING_PLAN.md)
- [ANE HWX and MLIR analysis](docs/ANE_HWX_MLIR_ANALYSIS.md): reading the compiled ANE program, 8-bit (INT8 / FP8) fusion rules, validating quantized or fused graphs
- [Techniques and limitations](docs/TECHNIQUES.md)
- [Session lessons and troubleshooting](docs/SESSION_LESSONS.md)
- [Quality benchmark plan](docs/BENCHMARK_PLAN.md)
- [Serving-session performance analysis](docs/PERFORMANCE_SESSION.md)
- [Experiment guide](docs/EXPERIMENTS.md) and [M3U pipeline archive](pipelines/m3u/README.md)
- [Release checklist](docs/RELEASE.md) and [validation records](docs/VALIDATION.md)

### Hybrid Neural Engine + GPU (experimental, M6)

Research only, not part of the release: branch `v8-gpu-ane-prefill`, code and notes in
[research/v8_prefill](research/v8_prefill/README.md) (research name V8 there, unrelated to the INT8 V cache above).
Read the article [One model, two accelerators](research/v8_prefill/ARTICLE_ANE_GPU_M6.md) for the full story; the build
is on Hugging Face as [anemll/anemll-forge-qwen3.8-27B-V8-96K](https://huggingface.co/anemll/anemll-forge-qwen3.8-27B-V8-96K). The
hybrid runs one model on the Neural Engine and the GPU at the same time: every FFN stays on the Neural Engine, and the
GPU runs the token mixers (DeltaNet and attention) from the same weights in memory.

- **Prefill** is the main gain, about twice the Neural Engine alone. On a 96K server: 590 to 660 tok/s at 2K to 16K,
  540 at 32K, 420 at 64K and 350 at 95K, against about 300 at 2K to 8K and 180 at 96K for the Neural Engine alone.
- **Decode** gets faster at long context. Each verification step moves the attention over the KV history to the GPU,
  between two Neural Engine calls whose programs are the same for every context length: the decode cycle drops from
  153 to 141 ms at 64K (8% faster) and from 155 to 149 ms at 95K (4%). Up to 32K, where the Neural Engine's attention
  is already short, decode is unchanged.
- **Deploy.** The served build (`coreai/m6-96k-dec8ts`) with a portable GPU-table kit and the build, deploy and test
  steps: [research/v8_prefill/hf/DEPLOY.md](research/v8_prefill/hf/DEPLOY.md).

**Why it needs SIP off and root.** Core AI is not designed to run one model on the Neural Engine and the GPU at the
same time: it gives the GPU no way to use the weights the Neural Engine already holds. Apple may support this in the
future; for research, the hybrid works around it, and the GPU reads those weights directly instead of keeping a
second copy. Core AI packages carry no compiled Neural Engine program: macOS's ANE compiler service (`aned`)
compiles each package on the Mac at first load and keeps the result, `model.hwx`, in
`/Library/Caches/com.apple.aned/<macOS build>/ModelAssetsCache/`. The hybrid maps the weight segments of those files
(10.8 GiB for its eight packages) read-only into Metal buffers and decodes the Neural Engine's palettized layout in its
own kernels; a GPU copy would need another 10.8 GiB on a 32 GB Mac. That directory belongs to root with mode 700, so a
normal user cannot open it: one `sudo chmod +a` grants your user read access (an inherited ACL; nothing is written to
the cache). The cache also has macOS's `datavault` flag, which System Integrity Protection enforces even against root,
so SIP must be disabled (from macOS Recovery), which lowers the security of the whole Mac: use a dedicated research
machine. The GPU tables point into the compiled files and match only the M6 compiler's output: the Hugging Face kit
ships the development M6's tables with a hash of each compiled program and installs them when the local compile
matches (same macOS build); otherwise, and after every recompile (a macOS update or a cache purge), they are rebuilt
from the public export. Other chips are not supported. Commands and
details: [Requirements: root and SIP](research/v8_prefill/README.md#requirements-root-and-sip).

### Tree verification (tree8, M6)

Decoding is speculative: the DFlash2 drafter proposes a block of 7 tokens per cycle on the Neural Engine (16
candidates per position), and one 8-row target call verifies them. Tree verification (tree8, served since 21 Nov)
keeps those 8 rows but fills them with a tree instead of one chain:

- **The tree.** Row 0 is the anchor; the other 7 rows are the drafter's most probable continuations, chosen best first
  on path probability (up to 4 children per node). Each row attends to the KV history and to its own ancestors only.
  A draft with a single path runs on the served chain entry; only a fork pays for the tree entry (ancestor masks and
  the `corrx0` DeltaNet short-convolution correction, which keeps chain replies bit-identical: 45/45).
- **The accepted path** is committed through the existing chain routine: the selected DeltaNet pending state and
  convolution rows are packed, the new KV rows compacted and the drafter's features gathered in path order. Sampled
  requests (Pi, temperature 1.0) accept child by child with the chain's rejection rule.
- **Across both engines.** At the 96K entry the verification's attention runs on the GPU between Neural Engine calls,
  and the Metal kernel applies the same ancestor mask.
- **Sliced KV widths (22 Nov).** Verify entries at 24K / 40K / 48K / 56K bind the KV segments of the next larger
  entry and attend only over the prefix in use (logits identical on 471 checked calls).

| measurement (M6, client tok/s) | result |
|---|---|
| greedy, 2K to 64K rungs | +1.9% to +6.5% over the chain (2K: 45.80 against 42.74) |
| sampled (Pi-like), two 36-request blocks | +8.5% and +10.2% pooled; tool-agent subset -1.6% / -3.9% |
| sliced widths, 19-turn Pi-like session (8.6K to 55.5K) | +3.4% pooled (+2.5% without one slow baseline seed; +5.7% at 32K to 57K), 152 of 152 replies identical |

Wider trees do not pay on the Neural Engine: 16 or 32 verify rows cost +26-39% or +87-116% per call, and timing probes
with replay put the best wider tree only 1.6% ahead at 8K. Also measured and not kept: per-cycle tree / chain choice, prompt
lookup for Pi, JetSpec++ (projected 12-46% slower on the serial schedule), drafting ahead during the verify, and
rescoring the tree. Switches: `TREE=0` serves the chain, `RUNG_SLICE=` (empty) the build without slicing. Write-up,
prior art and every result: [research/v8_prefill/TREE_VERIFY.md](research/v8_prefill/TREE_VERIFY.md); deployment: [research/v8_prefill/hf/DEPLOY.md](research/v8_prefill/hf/DEPLOY.md).

## Contributing

Bug reports, documentation improvements, reproducible experiments, and focused pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, validation, benchmark reporting, and handling sensitive trace data.

## License and attribution

Independently authored ANEMLL Forge code and documentation are licensed under **[MIT](LICENSE)**. Third-party code, model weights, and quantization assets retain their applicable upstream licenses and notices and are **not** relicensed under MIT:

- **Qwen / Alibaba Cloud (`Qwen3.8-27B` & `Qwen4-35B-A3B`, Apache License 2.0):** All Qwen-derived model weights and CoreAI `.aimodelc` exports follow Alibaba Cloud / Qwen's upstream Apache 2.0 license and redistribution requirements. The Qwen3.8 bundle preserves the [Qwen license](release/huggingface/LICENSE), [attribution notice](release/huggingface/NOTICE), and [modification record](release/huggingface/MODIFICATIONS.md). The DFlash2 drafter carries its own upstream license and notices. Read [model attribution and redistribution requirements](docs/ATTRIBUTION.md).
- **Qwen4-35B-A3B `v0.1.x-alpha` prior ANEMLL & upstream work** (full details in [`README_QWEN4_35B_ALPHA.md`](README_QWEN4_35B_ALPHA.md)):
  - **Prior ANEMLL repositories** (MIT): [`Anemll/anemll-flash-llama.cpp`](https://github.com/Anemll/anemll-flash-llama.cpp) (Flash-MoE NVMe SSD streaming & expert caching), [`Anemll/anemll`](https://github.com/Anemll/anemll), and [`Anemll/anemll-forge`](https://github.com/Anemll/anemll-forge).
  - **[`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)** (Apache-2.0): 2.75 bpw GSQ-RCO `IQ2_S` routed MoE backbone quantization (`5ad37d06`).
  - **[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)** (Apache-2.0): `IQ4_NL` 20.5B Engram PLE n-gram table and Dec 7 standalone `Q4_K` MTP drafter (`252c8a4e`).
  - **[`antirez/ds4`](https://github.com/antirez/ds4) & [`antirez/qwen4-35b-a3b-gguf`](https://huggingface.co/antirez/qwen4-35b-a3b-gguf)** (Salvatore Sanfilippo, MIT / Apache-2.0): reference Qwen4 model details (`ds4`) and BF16/Q4_K reference checkpoint (`8afcea34`) used for numerical parity verification.
  - **GGML / `llama.cpp` community** (MIT): GGUF file format specification and `IQ2_S`/`IQ4_NL`/`Q4_K`/`Q5_K` quantization schemes *(the Anemll Forge Qwen4 runtime itself contains zero `llama.cpp`/`ggml` code or symbols)*.

This is an independent ANEMLL project; no endorsement by Qwen, Alibaba Cloud, ISTA-DASLab, Unsloth, the drafter authors, or Apple is claimed.
