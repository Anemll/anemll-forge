# v0.2.6 candidates against released v0.2.5: M5 Ultra A/B pack

> **Status: correctness-qualified on M6 and M5 Max including `prefill32k` (ready for M5 Ultra A/B testing once pushed; not a release).** Commit `f617541` (identical engine/pack code and opt-in arms to HEAD) passed strict `ab_pack.py verify` (**85/85** checks, 76 launches, 0 gaps, covering all 5 decode prompts + `prefill4k`/`prefill16k`/`prefill32k`) and `verify --chunk 8192` (**85/85** checks, 76 launches, 0 gaps) on both Apple M6 (`602/602` protected files unchanged, `100.0%` experts resident, `lowpowermode 0`, `copy` active on `code_edit` `53/69` and `echo` `59/65`) and Apple M5 Max (`1,329/1,329` protected files unchanged, `100.0%` experts resident, AC High Power `powermode 2`, `copy` active on `code_edit` `53/68` and `echo` `59/65`). Prior history preserved: commit `d5179ab` (before `prefill32k` was added) also passed 75/75 native and 75/75 `--chunk 8192` on both chips; earlier commit `76ac395` passed 31/31 checks on M6 (33 launches); commit `543897b` (which used `Q4H_DEC_SHEXP_FOLD=1` and `Q4H_CONTEXT_COPY_SHORT_MATCH=8 Q4H_CONTEXT_COPY_SHORT_REQUIRE_HEAD=1`) failed strict 46-launch `verify` on M6 (`50/51`, `copy` `code_edit`) and M5 Max (`48/51`, `copy` `code_edit` and `decode_opt` `code_edit`/`c11`), and failed standalone M6 `decode_opt` on `tetris`/`prose`. This pack stages `Q4H_DEC_SHEXP_FOLD=2` and `Q4H_CONTEXT_COPY_SHORT_MATCH=0` as explicit opt-in pack arms while leaving engine defaults unchanged (**note: running the M5 Max candidate binary outside this pack still defaults to `Q4H_DEC_SHEXP_FOLD=1` and `Q4H_CONTEXT_COPY_SHORT_MATCH=8`; all switches default to OFF on M5 Ultra**). Counterbalanced `ab_pack.py bench` timings for `f617541` are not yet recorded here, and the pack has never run on an M5 Ultra.

This pack answers one question first: **does M5 Ultra decode faster with these changes, with the same output?**
Prefill comes second. No Ultra result exists yet. The candidates were chosen from M5 Max runs, which prove nothing about Ultra.

## What is compared

| Arm | App | Switches | What it does |
|---|---|---|---|
| `release` | v0.2.5, unmodified | none | the baseline |
| `off` | candidate | all v0.2.6 switches explicitly `0` | noise check: must equal `release` exactly |
| `copy` (decode) | candidate | `Q4H_CONTEXT_COPY=1 Q4H_CONTEXT_COPY_SHORT_MATCH=0` | experimental opt-in arm: drafts repeated text (`>=12`-token matches only) from the prompt or reply instead of running the drafter |
| `decode_opt` (decode) | candidate | `Q4H_DEC_H1_FAST=1 Q4H_DEC_H1_SCAN256=1 Q4H_DEC_RTG_FAST=1 Q4H_DEC_SCHED_FAST=1 Q4H_DEC_EH_FAST=1 Q4H_DEC_MTP_MOE_FAST=1 Q4H_DEC_MOE_REG=1 Q4H_DEC_SHEXP_FOLD=2 Q4H_DEC_HC_HEAD_FAST=0` | experimental opt-in arm: 8 GPU decode kernel and scheduling changes (`Q4H_DEC_SHEXP_FOLD=2`, `T=5..8` MMA only; `Q4H_DEC_HC_HEAD_FAST=0`) |
| `wide_spread` (decode) | candidate | `Q4H_WIDE_SPREAD=1` | 6 wide-spread GPU decode kernels (fixed `S=8`, 32-thr `moe_reduce8`) |
| `decode_all` (decode) | candidate | `decode_opt` + `wide_spread` + `copy` | combined decode stack |
| `trim39` (prefill) | candidate | `Q4H_PF_LAST_TRIM=3` | runs the last layer only for the final ~256 prompt rows (OFF by default) |
| `kernels` (prefill) | candidate | `Q4H_PF_ROUTER_FAST=2 Q4H_PF_GDN_FAST=1` | two prefill kernels (router + GDN norm-gate) |
| `exact4` (prefill) | candidate | `kernels` + `Q4H_PF_SHEXP_GATE_FAST=2 Q4H_PF_MHC_FAST=1` | four prefill switches (`kernels` + shared-expert gate + mHC down/up) |
| `all` | candidate | `copy` + `trim39` + `kernels` | checks that they work together |

All switches default to **OFF on M5 Ultra** (`off` explicitly sets every v0.2.6 switch to `0` so noise checks work uniformly on M6 and M5 Max as well; note that outside this pack, M5 Max engine defaults still enable `Q4H_DEC_SHEXP_FOLD=1` and `Q4H_CONTEXT_COPY_SHORT_MATCH=8` until full qualification). The released app is built from its own commit, so the baseline is the real v0.2.5. Note that `ACTIVE["copy"]` matches `0 of N cycles` too, so inspect `Copied cycles, tokens accepted` in `report.md` to confirm non-vacuous copy activity on `code_edit`/`echo`.

**M5 Max evidence so far** comes from earlier builds (predating `Q4H_CONTEXT_COPY_SHORT_MATCH=0`), not from this pack:

| Change | Measured on one M5 Max | Output |
|---|---|---|
| `copy` | +14 to +15% on a code edit, +23 to +26% on verbatim echo, about 0 on code, prose and Tetris prompts. One launch per setting, against the same build with switches off | same tokens |
| `trim39` | prefill +2.0% at 4K, +2.8% at 16K, +2.6% at 32K. Four paired rounds against v0.2.5 | same tokens on these three prompts, **different tokens on two others** (3K code, 30K text) |
| `trim39` + `kernels` | prefill +3.0%, +3.8%, +5.4% at the same sizes, same method | as above |

**Copy can slow down replies after long prompts.** On the M5 Max, adding copy together with another switch turned a +4.8 to +6.5% decode gain into a 1.3 to 4.2% loss after 9K, 16K and 32K prompts. Which of the two switches caused it has not been isolated. In one M6 run of this pack at 16K, copy alone proposed 14 tokens and 1 was accepted.

## Exact versions

| Item | Version |
|---|---|
| Source | https://github.com/Anemll/anemll-forge |
| Baseline | v0.2.5, branch `qwen4-35B`, commit `2cddd10d9a6866db36ca75c2b5229456f161a89f` |
| Candidate | the commit you check out; `report.md` records it, the files it changes and both app hashes |
| Model | Qwen4-35B-A3B: GSQ-RCO `IQ2_S` weights, `IQ4_NL` engram table, `Q4_K` drafter |
| Model files | https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE at revision `4e544ca8b5eeb3aa7a960d9545de492bbc5549ad` |
| Checksums | [`model.sha256`](model.sha256) |
| Prompts | `c11`, `prose`, `tetris` and `prefill4k/16k/32k` are built into v0.2.5; `code_edit` and `echo` are in [`prompts/`](prompts) |

The two prompt files are sent as they are: `echo.txt` includes the chat markers, `code_edit.txt` is plain text without them.

Prompt checksums (SHA-256):

- `code_edit.txt`: `f3ff5744ac860b97a121bc253e2cc8aeb5f4ad6fb8d276e77ab267f285872a65`
- `echo.txt`: `d03e18823ae729f3946fd85ebde795e2ecea51bb7491b0bee089b98d66e52f01`

## Before you start

- **Mac:** M5 Ultra, macOS 27.0 or later. Someone must be logged in to the desktop: the app needs a window session, and a launch over SSH before login can hang.
- **Tools:** the full Xcode app with the macOS 27 SDK, opened once so its licence is accepted. It supplies `git`, `xcodebuild` and `python3` (3.9 or later). The Command Line Tools alone are not enough, and the pack cannot use an app built another way. There are no packages to install, and no signing account is needed.
- **Model:** the Anemll Forge Mac app with Qwen4-35B fully downloaded (about 28 GB) **and loaded once**. Loading it writes `draft_head_q4_0_73k.bin`, which is not in the download. The pack reads the files in place and downloads nothing.
- **Disk:** allow 5 GB for builds and results. Builds plus one `verify` took 1.0 GB on an M6.
- **Quiet machine:** quit Forge, model servers, builds and heavy apps. Ask before stopping anything that is not yours.
- **Power:** plug in and note the current mode. If you benchmark in High Power, set it in System Settings, keep it for the whole session and set it back afterwards. The script records the mode and never changes it.

## Get the source

Replace `BENCHMARK_BRANCH` with the branch named where you found this pack. `git status --short research/qwen4` must print nothing.

```sh
git clone https://github.com/Anemll/anemll-forge.git
cd anemll-forge
git checkout BENCHMARK_BRANCH
git cat-file -e 2cddd10d9a6866db36ca75c2b5229456f161a89f || git fetch origin qwen4-35B
git status --short research/qwen4
```

Use a full clone. A shallow or single-branch clone may lack the baseline commit.

## Check the model files

The script auto-detects the folder your app uses (including custom settings and the sandbox container `~/Library/Containers/com.anemll.forge/Data/Library/Application Support/AnemllForge`). The shell checksum command below falls back only to `~/Library/Application Support/AnemllForge` when `ANEMLL_FORGE_DATA_DIR` is unset or empty (behavior with an empty variable or custom/sandbox path in this shell snippet has not been tested directly). If your weights live in a custom folder or the sandbox container, run `export ANEMLL_FORGE_DATA_DIR="/your/weights/folder"` (the folder containing `small_weights.bin`) in the same shell first and keep it set for every later command. Then verify the checksums from the repo root:

```sh
SUMS="$PWD/research/qwen4/v026_ab/model.sha256"
( cd "${ANEMLL_FORGE_DATA_DIR:-$HOME/Library/Application Support/AnemllForge}" && shasum -a 256 -c "$SUMS" )
```

All five lines must say `OK`. This reads 27 GB, so do it before benchmarking, not during it. The script itself checks only the file sizes.

## Run it

Run step 1 first (`OUT` must be a new folder; `selftest` checks that the comparer catches planted errors; `preflight` is read-only; `verify` runs 76 to 79 launches, source-derived, covering all 5 decode prompts plus `prefill4k`, `prefill16k`, and `prefill32k` including `all` at all three lengths, with up to 79 if v0.2.5 paths split on all three prefill prompts):

```sh
cd research/qwen4/v026_ab
OUT="$HOME/forge_ab_$(date +%Y%m%d_%H%M%S)"
python3 ab_pack.py selftest
python3 ab_pack.py preflight
python3 ab_pack.py build --out "$OUT"
python3 ab_pack.py verify --out "$OUT"
```

**STOP and check `verify` output before running any `bench` command.** Standalone `bench` does **not** automatically enforce prior `verify` success (unlike `short`, which exits before `bench` on `NOT QUALIFIED`). If `verify` fails, `report` still writes `report.md` and `results.json` marked `NOT QUALIFIED`, does not count timings for any arm or workload whose correctness is not `PASS` (or when any current-build verify group in `$OUT` failed), and exits with `STOP: NOT QUALIFIED`.

- If `verify` prints `NOT QUALIFIED`, **do not run `bench`**: skip directly to the `report` block below in the same shell and send `report.md` and `results.json`.
- Only if `verify` ends with `QUALIFIED` (or `QUALIFIED WITH GAPS` for a listed split-path `copy` gap), run the decode timing block below **in the same shell** (so `$OUT` stays set; 150 launches at default 6 rounds, or pass `--rounds 4` for 100 launches; source-derived):

```sh
python3 ab_pack.py bench --out "$OUT"
```

Optional prefill timing (only after `QUALIFIED` or `QUALIFIED WITH GAPS`, in the same shell; 108 launches across verified `prefill4k`, `prefill16k`, and `prefill32k` at default 6 rounds, or pass `--rounds 4` for 72 launches; source-derived):

```sh
python3 ab_pack.py bench --out "$OUT" --suite prefill
```

Optional draft stop-margin sweep on the released app (in the same shell; 128 launches, source-derived; see below):

```sh
python3 ab_pack.py margins --out "$OUT"
```

Generate the report (in the same shell):

```sh
python3 ab_pack.py report --out "$OUT"
```

On `f617541` (including `prefill32k`), the two builds took 42 seconds each on M6 (40 seconds each on M5 Max in High Power), and the full 76-launch `verify` (85 checks) took about 18 minutes on M6 and 11 minutes on M5 Max (High Power); both native and `--chunk 8192` runs passed `85/85` checks on both chips. Earlier on `d5179ab` (64 launches, before `prefill32k`), `verify` took about 13 minutes on M6 and 13.5 minutes on M5 Max (Low Power), passing `75/75` native and `75/75` `--chunk 8192`. Earlier on `543897b`, the 46-launch `verify` (3 decode prompts) plus builds took about 12 minutes on M6 and 8 minutes on M5 Max (both failed strict verification). The `bench`, `short`, `margins`, and 79-launch split-path counts above are derived from `ab_pack.py` and have not yet been observed in a full run; nothing has been measured on an M5 Ultra.

`python3 ab_pack.py short --out "$OUT"` runs the builds, a reduced correctness pass (`code_edit`, `prefill4k` full-score eval only—**skipping the `prefill16k` full-score eval check**—and `prefill16k` `trim39`/`all`), 4 decode rounds on `code_edit` only, and the report (40 or 41 launches, source-derived; refuses custom `--work` outside `code_edit` and unverified custom `--arms`). A `short` run prints `SHORT QUALIFIED` and is **not** full pack qualification (it omits `c11`, `echo`, `prose`, `tetris`, `prefill4k` `trim39`/`all`, and `prefill16k` full-score eval). You can add `--minutes N` as a hard wall-clock cap, **but hitting `--minutes N` marks the session unfinished (`finished=False`) and discards all candidate timings in that session (`incomplete: not counted`)**, not only the unrun rounds; there is no measured evidence that 25 minutes completes `short`.

If a command prints `STOP`, keep the folder, read the message and fix the cause. Do not edit the script or skip a check to get past it.

## What protects your machine

- Every launch uses the app's `-no_cache_mutations` guard, and both apps are checked for it before they run.
- Model caches, app records, preferences and the weights folder are listed (size and time) before the first launch, and compared after the first launch and at the end. Any change stops the run.
- Nothing is launched while another Forge app, a compiler, or a process using most of a CPU core is active, or while the GPU is more than 5% busy. A screen-sharing window can be enough. This is checked before every launch, twice, 3 seconds apart. It cannot see work someone is about to start, so agree on a time slot on a shared machine.
- If a Forge app has to stay open, pass its process ID with `--allow-pid`. The script stops if that app uses the CPU or GPU.
- A launch is stopped if it takes more than 5 minutes or swap grows by more than 1 GB. The script only stops apps it started.
- It writes only to `$OUT`. Do not open the built apps by double-clicking: that would run them without the guard.
- Not covered: macOS keeps its own compiled-shader cache for each new app, and system-owned Neural Engine caches cannot be listed without admin rights. These runs use no Neural Engine layers.

## Correctness: what is checked and what is not

v0.2.5 checks drafts in two ways: **chained** on the GPU (normal use) and **unchained** (after position 6,144, or while logging drafts). On an 80-core M5 Ultra these two paths gave different text on `c11` with nothing else changed ([#24](https://github.com/Anemll/anemll-forge/issues/24)). When those two v0.2.5 paths differ on a prompt:
- `off` is compared with `release` both unchained (must be `EXACT`).
- `wide_spread` and `decode_opt` are compared with `off` only when their draft cycles match; if their draft cycles differ from `off` on a split-path prompt, the check records **`FAIL`** (never an excused gap).
- `copy` is compared with `off` if its draft cycles match `off`; if `copy` altered draft cycles on a split-path prompt (with clean `copy` and `off` captures), its same-width check is skipped (because `Q4H_DRAFT_LOG=1` runs unchained) and `rows` is recorded as `UNSUPPORTED` (`GAP`). `verify` then ends `QUALIFIED WITH GAPS` only if tokens match (`FAIL` always overrides `GAP`) and all other required checks pass; `report` names the gap and omits that prompt's `copy` timing.

All saved `543897b`, `d5179ab`, and `f617541` verifies on M6 and M5 Max had matching v0.2.5 paths (`paths: SAME`), so split-path behavior is covered by `selftest` and source review and has not yet been exercised in a real hardware run.

In `report`, each timing session is gated only by a compatible `verify` session matching the same build hashes (`app_hashes`), arm switch maps (`arms_env`), and chunk size (`chunk`). Valid matching retries of the same scope and chunk supersede earlier attempts (and conversely, an interrupted or failed retry of the same group replaces an earlier pass and fails closed until another clean matching run completes). A passing `short` or `--chunk 8192` verify never overrides a failed full/default-chunk run, a `--chunk 8192` verify never gates default-chunk timings, and legacy sessions lacking explicit scope/provenance metadata fail closed as `NOT QUALIFIED`.

**Compatibility-binding limits:** Cross-session matching checks `(scope, chunk, app_hashes, arms_env)` only—it does not cross-check arbitrary launch CLI flags, expert cache sizes across separate sessions, weights directory/checksums, or `ab_pack.py` script versions across sessions (within a single session, `settings_differ` checks consistent CLI flags and expert cache size per workload). Always start a fresh `$OUT` folder after updating the script or after legacy runs.

| Check | Status |
|---|---|
| Generated token IDs (64-bit hash), token count, draft counts | `off` must match a normal v0.2.5 run. Every other arm must give the same tokens; its draft counts may differ |
| Values fed to the output head, for every generated token | Exact bytes for all 5 decode prompts (`code_edit`, `echo`, `c11`, `prose`, `tetris`). `off`, `wide_spread` and `decode_opt` against v0.2.5 when v0.2.5 paths match (`off` unchained vs `release`, and `wide_spread`/`decode_opt` vs `off` requiring matching draft cycles if v0.2.5 paths differ). `copy` against the same drafts sent through v0.2.5's own verify step when paths match. `trim39` and `all` with one token at a time on `prefill4k`/`prefill16k`/`prefill32k` |
| Full-vocabulary logits at 192 prompt positions | Exact bytes, for `off`, `kernels` and `exact4` on `prefill4k`, `prefill16k` and `prefill32k` |
| How far token scores move when the draft count changes | Measured for `copy`, `wide_spread` and `decode_opt`, next to v0.2.5 with 5 drafts instead of 7. No pass limit |
| Passkey in long prompts | Checked |
| Finite, nonzero, non-repeating data and correct row alignment | Checked, with planted errors in `selftest`. When CPU FP32 `row_scores` and the Metal head split on a top-1 near-tie (`<= 0.02` score gap, at most 4 positions / 64 combos), `capture` accepts and logs the tie only if flipping those near-tie positions reproduces the exact 64-bit app token hash; byte-exact head-input row comparison (`compare_rows`) is unchanged |
| `copy` rows on a prompt where v0.2.5's two paths differ and `copy` changed draft cycles | **Gap** (`UNSUPPORTED`; same-width check skipped). Listed in `QUALIFIED WITH GAPS`, and that prompt's `copy` timing is not counted |
| Unverified workloads (for example running `prefill32k` or `c11` after only a `--short` verify) | **Gap.** `report` fails closed and marks them `not counted: workload not verified` |
| The released two-stage output head | **Gap.** It is an approximation in v0.2.5. The checks read its input, not its error |
| Full-vocabulary logits for `trim39` at prompt positions | **Gap.** The hook reads rows the trim skips, and turns the trim off |
| Quality on public test sets, sampling, follow-up turns, images, the KV8 format, contexts over 32K | **Gap.** Not tested |

**Matching token hashes prove the same text, not the same logits.** Only the byte comparisons say something about the numbers, and only for the positions they cover.

`verify` ends with one of four outcomes:

- **QUALIFIED**: every planned comparison in the full suite ran and passed, with no split-path gaps (if run with `--chunk 8192`, labeled `chunk=8192 only — not default-chunk qualification`).
- **QUALIFIED WITH GAPS**: every checkable comparison in the full suite passed, but one or more split-path `copy` row checks were `UNSUPPORTED` and skipped (named explicitly; their timings are not counted; does not claim every planned comparison passed).
- **SHORT QUALIFIED** *(or **SHORT QUALIFIED WITH GAPS**)*: only the narrowed `--short` subset passed (omits `c11`, `echo`, `prose`, `tetris`, `prefill4k` `trim39`/`all`, and `prefill16k` full-score eval) — **not** full pack qualification.
- **NOT QUALIFIED**: something failed, is missing, or lacks valid scope/provenance. Send the report anyway, do not run `bench`, and do not quote timings.

M5 Ultra reads prompts in chunks of 8,192 tokens, other Macs in 4,224. `verify --chunk 8192` tests the Ultra size on another chip. It checks correctness only.

## How speed is judged

- Each launch runs the prompt twice and times the second run.
- Order is counterbalanced: every order also runs in reverse, and the starting arm rotates.
- Changes are paired within a round. The report gives the median and the range.
- "Faster" needs at least 4 completed rounds, the same tokens, passed correctness checks for that arm **and that specific workload**, the same direction in every round, and a median change larger than the biggest `off`-to-`release` difference.
- **Incomplete or stopped sessions** (including any session stopped early by `--minutes N`, which sets `finished=False`) discard **all** candidate timings in that session (`incomplete: not counted`), not only the missing rounds. Individual cells missing a round or with a failed launch in that workload are also marked `incomplete: not counted`.
- **Runs with different tokens never count as a speedup**, for decode or prefill.

## Optional: draft stop margins

`margins` runs the released app with 8 settings of `-mtp_margin` / `-mtp_margin_hi`. It needs no candidate code. The defaults are 1.4/2.8 on M5 Ultra and 0.6/1.4 on M5 Max.

An M5 Max sweep of seven settings on four prompts ran each setting once. The code edit and Tetris prompts kept the same tokens at every setting and moved by about ±2%, too little to rank settings from single launches. The code and prose prompts produced **different tokens at every setting**, so their speeds are not like for like. No setting is proven better on Max, and the sweep says nothing about Ultra.

This suite checks token hashes and draft counts, not numeric rows. The older `bench_m5u_session.sh` and `profile_mac_gpu.sh` compare only 0.6/1.4 with 1.4/2.8.

## Reporting back

Send `report.md` and `results.json`. The home folder path and the names of your other apps are removed, and the computer name is never recorded, but read both files before sending them. Keep the rest of `$OUT` to yourself: raw logs may contain personal paths. Say what the power mode was and whether anything else was running. Include failed and slower results.

## Limits

- One machine and a few prompts. The copy gain depends on how much of the output repeats earlier text.
- Greedy decoding only.
- Results belong to the chip named at the top of the report. Do not carry them over to another chip.

## For maintainers

- The engine switches and this folder are separate commits on top of v0.2.5. The folder needs the switches.
- On a branch with other engine changes, `2cddd10` is no longer the right baseline. Pass `--baseline` with the commit just before the engine switches. `report.md` then compares against that commit, not v0.2.5. `provenance.json` lists every file that differs.
- `q4_dense_kernels_src.h` holds the same shader text as `q4_dense_kernels.metal`. In v0.2.5 the header is one blank line shorter than `m6_ane/build.sh` would write. The build step checks the text and records both hashes. The app compiles its shaders when it starts, so the build needs no separate Metal toolchain.
- To add a candidate: put its switch in `ARMS` and a log line that proves it ran in `ACTIVE`, both at the top of `ab_pack.py`.
- Context copy and the shorter last layer build on work from Eigen Labs / Darkbloom, oMLX and TensorFold. Keep [`V026_THIRD_PARTY_NOTICES.md`](../m6_ane/V026_THIRD_PARTY_NOTICES.md) and the Apache licence file next to it with the engine commit, and with any app built from it that you distribute.

One launch by hand, as the script does it on an M5 Ultra (`>= 48 GiB` memory uses `-moe_cache_mib 24000`; Macs with `< 48 GiB` use `16000`; M5-family Macs use `MPSGRAPH_ANE_BONDED_COMPILE_MODE=1`, M6 uses `2`; decode, `copy` arm; if your weights are in a custom folder or the sandbox container, export `ANEMLL_FORGE_DATA_DIR` first so the fallback path below is not used):

```sh
env Q4H_NO_CACHE_MUTATIONS=1 Q4H_SKIP_BOOT_CACHE_VERIFY=1 MPSGRAPH_ANE_BONDED_COMPILE_MODE=1 \
    ANEMLL_FORGE_DATA_DIR="${ANEMLL_FORGE_DATA_DIR:-$HOME/Library/Application Support/AnemllForge}" Q4H_CONTEXT_COPY=1 Q4H_CONTEXT_COPY_SHORT_MATCH=0 \
  "$OUT/candidate/dd/Build/Products/Release/AnemllForgeMac.app/Contents/MacOS/AnemllForgeMac" \
    -hybrid_full -autoexit -no_cache_mutations -NSAppSleepDisabled YES -ane_layers 0 -moe_cache_mib 24000 \
    -kv_fmt fp16 -max_ctx 16384 -n_gen 512 -runs 2 -prompt "file:$PWD/prompts/code_edit.txt" -prompt_tokens 15808 -mtp 7
```
