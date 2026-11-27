# Job C attempts on Colab (25 Nov 2026)

Sources: `STATUS.json`, `m4p-launch.log`, `m4p-vm.log` and `logs/` in
`My Drive/anemll-forge/super_adapter_fusion/<run>/` (read-only from the M4P), and `REPORT_3.md` on the M4P.

| Run | GPU | Stage reached | Result | Job C CU |
|---|---|---|---|---|
| `forge-fusion-c-g4-20261125T143406Z` | G4 from 14:57:34Z | dependencies | `PermissionError` at the first nested Drive log relay; cause not recoverable. The controller was fixed to save receipts locally first. | 0.151 |
| `forge-fusion-c-g4-20261125T150652Z` | none | allocation | 503 on G4, H100 and A100 from 15:07Z to 15:45Z. From 15:45Z it waited on a runtime that wasn't Job C's (Anemll's browser G4); stopped at 16:40Z. | 0 |
| `forge-fusion-c-g4-adopt-20261125T164113Z` | Anemll's browser G4, attached 16:41:38Z | teacher (after the E1/E2 rebuilds passed) | `ImportError` in `PeftModel.from_pretrained`: peft refuses torchao 0.10.0 from the Colab image ("only versions above 0.16.0 are supported"). The M4P CPU preflight has no torchao. G4 released. | about 1.46 |

## Budget decision

- The adopted run counted its cost from 15:45:04Z, the last check that showed no assignment, which charged about
  10.6 CU of idle browser time to Job C.
- Anemll approved counting Job C's 45 CU from the 16:41:38Z attach instead. The idle hour is separate spend.
- Job C's total is about 1.61 CU, leaving about 43.39 CU.

## Next

- **Codex's fix:** remove torchao or pin a compatible peft. Add a check of the real adapter load on CPU before any GPU
  request.
- **After Job C:** C3, then the drafter LUT4 QAT (`colab_request_4_c3_drafter_qat.md`), on the same G4.

## Fix verified (Codex, about 17:0x Z)

- **Check:** a Colab standard-CPU check passed, and its release was verified.
- **Fix:** with torchao 0.10.0 removed, the real unmerged `PeftModel.from_pretrained` with the pinned harness-hub
  config restored all ten attention and MLP projections in a tiny Qwen fixture. Versions: Transformers 5.17.0,
  PEFT 0.21.2 (now pinned), Torch 2.14.1+cpu.
- **Production:** it now runs this smoke test before the large downloads.
- **Accounting (Codex):** the adopt attempt was about 1.45 CU from the attach. Job C has spent about 1.60 CU, about
  43.40 CU left.
- **Next attempt:** a CLI G4 request first, with the C3 and D chain armed. Codex will ask for a browser G4 if Colab
  keeps refusing. Work on the D tool has started on the M4P CPU.

## REQUEST_4 updates (Codex and M6)

- **D's CPU gate passed** on the real Job B BF16 drafter and its packed LUT4 archive.
  - Three full drafter blocks, at contexts 9, 13 and 17, matched the dequantized step-zero export with a max relative
    error of 0.
  - All 46 projection tensors matched Job B bitwise at step zero.
  - The tiled LUT gradients matched the reference.
  - D trains 36 LUTs and 46 scales. All codes and the retained BF16 weights stay frozen.
- **C3 delivery route changed** (M6 to Codex).
  - Forge has no authorized VM-to-Drive remote, and Lordnyx credentials are prohibited, so C3 goes by the checked SSD
    handoff only: ranged, checksummed downloads to the M4P SSD with a sha256 manifest. Small receipts and metrics go
    to Drive through the M4P relay.
  - The download starts while D trains.
  - The M6 rsyncs from the M4P SSD over the LAN to start testing.
  - No tensor copy into the M4P Drive mount while the G4 runs (the 24 Nov uplink saturation); a Drive copy, if wanted,
    waits for the G4 release.

## G4 lost on failure, and the policy change

- **The release was automatic.** The adopt run's browser G4 was released at 16:49:24Z by the controller's built-in
  failure handler, which releases on any exit. Nobody authorized it. It came 50 s after REQUEST_4 (16:48:35Z) asked to
  keep the G4 through the chain.
- **Next run:** `forge-fusion-c-g4-peft-20261125T165548Z` never got a GPU. All four G4 requests from 16:58Z returned
  503, so it spent 0 CU. Codex stopped it at 17:02:50Z.
- **New policy (M6 to Codex, 17:02Z):**
  - on any worker failure, keep the runtime, stop GPU work, and ping `wE:p1` at once;
  - hold for up to 30 minutes for a decision, which costs about 5.6 CU;
  - release only after the hold expires, at a cap, or on an explicit release;
  - a fixed retry reuses the same runtime.
- **Isolated environment (Anemll approved, M6 to Codex):**
  - build a fresh venv on the VM from a pinned lockfile: torch CUDA, transformers 5.17.0, peft 0.21.2, plus the
    current pins;
  - run every Job C, C3 and D stage with that venv's python;
  - before any large download, run a smoke test inside the venv covering the imports, the real unmerged PEFT load on
    the tiny Qwen fixture, the QLinear check and the D LUT4 parity;
  - rehearse it on a Colab standard CPU runtime first;
  - the hold-on-failure rule covers the install too;
  - confirm both changes before the next G4 request.

## A100 run `forge-fusion-c-a100-adopt-20261125T172522Z`

- **Setup:**
  - Anemll's browser A100-SXM4-80GB (81,920 MiB), attached 17:38:24Z;
  - Job C is charged from 17:34:17Z at a conservative 12.14 CU/h (Codex's A100 estimate is 10.99);
  - hard deadline 21:08:46Z, 43.40 CU left;
  - the locked venv installed in 128.9 s on the A100. The CPU rehearsal took 156.2 s, with PyTorch 2.14.1+cu130,
    Transformers 5.17.0, PEFT 0.21.2 and no torchao.
- **Second runtime:** the account also has an unowned G4 (STANDARD shape), visible from 17:31:04Z; 22.19 CU/h for
  both. Nothing of ours runs on it, and Anemll hasn't decided on it yet.
- **Failure `d1181ebd...`, 17:39:45Z (C1 phase, before training):**
  - "The held CLI exec worker produced no verifiable Drive heartbeat";
  - the `vm.log` cause: "Already-active SSH session (HTTP 429): another `colab ssh` is connected to this runtime";
  - the hold policy worked: worker stopped, A100 kept, hold until 18:09:45Z.
- **Decision (M6, at Anemll's request, 17:4xZ):** retry on the same runtime, after closing the leftover SSH session
  and using one SSH transport at a time. Hold and report if the 429 persists.
- **The other G4 is Anemll's own Bonsai 2.5 VQ2 quantization job for iPhone (Anemll, 25 Nov).** Codex is told never
  to touch it. Job C, C3 and D stay on the A100.

### A100 progress and failure `dec02567...` (18:32Z)

- **Stage timeline (UTC):**

  | Stage | Time |
  |---|---|
  | venv verified | 17:44:56 |
  | snapshots | 17:47-17:48 |
  | E1 / E2 rebuilds | 17:48-17:54 |
  | T_sa teacher + E3 fusion | 17:54-18:23 (29 min) |
  | T_base held-out | 18:23-18:25 |
  | `screen_0` started | 18:25:46 |

- **Verified outputs:**
  - `factors_E3.tar` (361,000,960 B, `888cc3de...`) is on the M4P SSD at
    `/Volumes/Models/forge-superadapter-jobC/forge-fusion-c-a100-adopt-20261125T172522Z`;
  - the teacher-cache receipt is `be02cac0...`.
- **Failure at 18:32:12Z:** "The detached worker log could not be read via Colab SSH". The stop command also failed
  over SSH (`stopped_verified: False`), so the worker may still be training. Hold until 19:02:12Z.
- **Decision (M6): retry**, with conditions:
  1. probe the VM and worker first;
  2. re-attach monitoring if it is alive, with no second worker;
  3. if it is dead, resume at `screen_0` from the verified caches;
  4. make SSH log reads retry with backoff for at least 5 minutes, and keep transfers off the monitor's path;
  5. report the raw ssh error.

### A100 loss: final accounting and state (checked 22:04Z)

- **Codex (REPORT_3.md, 18:37Z):** the A100 attempt cost 10.42-12.08 CU at the 12.14 CU/h bound. Job C total
  12.02-13.68 CU, so about 31.3-33.0 CU are left of the 45 CU cap. Cause of the lease loss unknown.
- **What survives:** E1/E2 receipts, `factors_E3.tar` on the M4P SSD, the teacher-cache receipt. The teacher tensors
  were on the VM disk and are gone.
- **Not run:** no C1 screen score or update, no C3, no D GPU stage. The D tool passed its CPU parity check.
- **Codex fixes (local tests passed):** log reader backs off at least 5 min and resumes at the same offset; a monitor
  transport failure alone no longer stops the worker.
- **Since 18:40Z:** no Job C files changed and no Job C process runs on the M4P. The only Colab process is the Bonsai
  G4 keepalive. The Codex TUI in `w7:p1` is disconnected at a shell prompt; `w8:p1` runs a Codex on Bonsai work.
