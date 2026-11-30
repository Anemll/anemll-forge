# Forge C1: one Hugging Face repo for ANE-only (main) and hybrid (v8-gpu-ane-prefill), 30 Nov 2026

Goal (Anemll): one more HF repo for the fused super-adapter (C1), `anemll/anemll-forge-qwen3.8-27B-96K-C1` (private
first), whose Core AI packages serve both the ANE-only runtime of the main branch and the Neural Engine + GPU hybrid of
the research branch; the TP2 branch (`RDMA-tp2`, worktree `anemll-forge-tp2`) and the TP2-C1 repo untouched.

## What was done

- `build_ane192k_c1.sh`: a separate ANE-only 192K build from the C1 export was started (09:19) and stopped at 09:22
  (`build_ane192k_c1.log`) when Anemll pointed out that the hybrid packages already carry the ANE-only entries; its
  partial output was deleted.
- The hybrid build `v8_dec8ts_c1` (27 Nov) does contain C1: its GPU tables' attention factors differ from the release
  build's and its DeltaNet factors are equal; its packages are 35 MB each larger than `v8_dec8ts` (8 layers of rank-32
  MLP factors, 4.3 MB each). Its manifest's `export` field still names the release export (copied template); the HF
  staging fixes the label.
- Main (worktree `anemll-forge-c1main`, branch `c1-ane` from `origin/main` 703131e): cherry-picked the runtime commits
  of `v8-gpu-ane-prefill` (segmented KV 85501a1, host-side speedups 63d03ed, KV_SEG default e1a1563), then 57c4fe6:
  shared-package (manifest `alias`) support in the runtime, compile, `--ctx` caps and the KL tool, tests, README.
- Hybrid (worktree `anemll-forge-hybrid`, branch `v8-gpu-ane-prefill`, uncommitted so far): `agent_deploy.sh
  VARIANT=c1` (+ the smoke stage now passes `--port`), `serve_v8_96k.sh DRAFT_DIR`, `adapter/hf_stage_c1.py`,
  `hf/README_c1.md`, `adapter/NOTICE_C1.txt`, `adapter/MODIFICATIONS_C1.md`, DEPLOY 8c, AGENTS note.

## ANE-only test on main (`ane_only_c1_test.sh`)

| step | result |
|---|---|
| `forge.py compile --ctx 16K` derive | 203 s, 10 GB copy on the SSD (`forge_state_c1test/builds/v8_dec8ts_c1-ctx16k-8d0e9df218d5`), target entries only |
| compile (8 chunks, head, drafter) | 5 min 08 s (`compile16k.log`); internal disk 39 -> 17 GiB (Core AI + aned caches) |
| KL-512, 8K entry (`kl512_c1_8k_summary.json`) | mean 0.0761, median 0.0140, p99 0.633, top-1 90.34 %, ppl 2.1141 |
| same trace: release 0.2 (`gate_kl512_tierA_s600`) / exact adapter (`gate_kl512_sa8k`) | 0.0518 / 0.0533 |
| KL C1 vs release build / vs exact-adapter build (`kl_c1_vs_*.json`) | 0.0294 / 0.0294 (exact adapter vs release: 0.0016) |
| server on 8767, CTX=16K, Job B drafter (`smoke.jsonl`, `server_start.log`) | correct replies; 60.7 tok/s at 7.0 tok/verify (code), 48.1 tok/s (arithmetic) |

The KV format is not the cause of the KL difference: release 0.1 scores 0.1838 at 8K in both kv8 and v8.

Job C's own final sweep (M4P `forge-superadapter-colab/jobs/request-3/forge-fusion-c-g4-resume-20261125T220649Z/
receipts/metrics.json`, 29 held-out agent sessions, 495,521 positions): KL to BF16 + adapter E0 (release) 0.6244, E1
(exact adapter) 0.6247, C1 0.3604; generated tokens only 0.0547 / 0.0516 / 0.0489; KL to BF16 without the adapter C1
0.3640. C1 trades distance on generic chat for agent sessions.

## Open

- Hybrid live test (stage the repo, `agent_deploy.sh VARIANT=c1` on a test port, smoke checksum, speeds on the
  branch's own code): needs a full compile of every entry, more than the 17 GiB left on the internal disk. The aned
  cache holds 169 orphaned programs (77.1 GB) for macOS 26C5047e (`scripts/ane_cache_cleanup.py`, report only);
  removing them needs sudo (`--delete-orphans`).
- The 27 Nov one-Mac speeds (TP2 article) ran the served v8_work copy with Neon's C fast dispatch, which is not on
  `v8-gpu-ane-prefill`; the card's hybrid speeds must come from the branch's code.
- Test caches of this run: the 16K copy above and its Core AI entries (delete with `scripts/coreai_cache_delete.py
  --delete <packages>` and the same python), kept until Anemll has tried the ANE-only server.

## Second Mac: m6b (24 GB, macOS 26C5047e), the staged repo as downloaded (`m6b/`, `m6b_c1_test.sh`, `m6b_window.sh`)

The repo was copied to m6b with every symlink resolved (14 GB in 80 s), plus main at c1-ane 57c4fe6.

| step | result |
|---|---|
| ANE only: derive 16K / compile | 21 s / 4 min 09 s |
| KL-512, 8K | mean 0.0761, median 0.0140, top-1 0.9034, ppl 2.1141; `kl.npy` and `q_top512_lp.npy` byte-identical to m6's (75f17118 / 68e35b55) |
| server smoke, port 8767 | the three replies identical to m6's, token for token; 61.1 tok/s (7.0 tok/verify), 48.3 tok/s (5.55) |
| hybrid prerequisite: forge.py compile of every entry (repo code snapshot) | 27 min 11 s (18 loads: the branch's compile loads each shared package twice, the second from the cache) |
| hybrid stages (kit pack, engines, tables, serve, smoke, bench) | skipped: aned's cache is not readable on m6b (needs the sudo chmod +a grant) |

The first attempt ran next to another agent's Bonsai-2.5 ane-only server on m6b:8766 and the swap watchdog stopped the
KL at sequence 39 (swap 266 -> 2061 MB; 17.9 GB wired on the 24 GB Mac); those 39 sequences already matched m6. Anemll
then approved stopping that server for the test: it was stopped at 10:53:08 after its last request (10:52:12, no open
connection), and restarted at 11:23:51 with its recorded command and environment (pid 42645; /v1/models after 10 s,
same model dir, drafter and ctx). Lock m6b-ane taken and released by claude-c1.

## Upload (private)

`hf_upload_c1.py` (on the SSD): repo anemll/anemll-forge-qwen3.8-27B-96K-C1 created PRIVATE; the finished parts uploaded
(63 files: 37 build, 10 drafter, 8 model, c1/, licence files, MODIFICATIONS.md); every file checked against the stage
(14 by LFS sha256, the rest by size). Card, DEPLOY / AGENTS, code snapshot and GPU-table kit wait for the hybrid test.

## Hybrid on m6b (`m6b/hybrid/`), 30 Nov 11:26-11:30, after Anemll's aned grant on m6b

Anemll confirmed nobody used the Bonsai server; the window stopped it at 11:26:30 and restarted it at 11:30:24 (pid
44207, /v1/models after 15 s, same model, drafter, ctx; lock released). `HYBRID_ONLY=1 IDLE_S=30 m6b_window.sh`:

| stage | result |
|---|---|
| kit pack (27 Nov tables `v8_dec8ts_c1_w` + m6b's compiled programs) | 1,344 files, 8 programs (copied into the stage: `gpu/w_dec8ts_c1`) |
| `agent_deploy.sh VARIANT=c1` engines / tables / serve | PASS / PASS / PASS (banners: uw dylibs, tree8 branched topc 4 tau 1.5, slices 24/40/48/56K) |
| smoke (2K tasks 1, 8) | checksum `4cd4f465a3695010`, 30.74 tok/s, 3.655 tok/verify |
| realistic_v1 2K, 9 tasks | 43.64 tok/s token-weighted, 5.026 tok/verify, checksum b331409e04f8ba78 |
| realistic_v1 32K, 9 tasks | 42.46 tok/s, 5.411 tok/verify, checksum 9e97b628091d60f9; cold prefill 32,138 tok in 62.5 s |

27 Nov one-Mac baseline (m6, development v8_work copy with C fast dispatch, topc 6 tau 1.2): 42.44 / 43.83 tok/s, 513 tok/s
cold prefill at 32K.

## Final upload (private)

Hybrid branch f2d9d7c (smoke checksum default, measured card), restaged with `--no-kit`, `hf_upload_c1.py final`: 5,190
files on the hub (37 build, 10 drafter, 8 model, 1,347 kit, 3,777 code, card and docs); all 5,189 stage files verified
(613 by LFS sha256). Still private. Before making it public: push `c1-ane` (main, 57c4fe6) and `v8-gpu-ane-prefill`
(f2d9d7c) to GitHub, since the card points at those commits.
