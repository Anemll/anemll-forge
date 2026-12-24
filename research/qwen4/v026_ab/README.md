# v0.2.6 candidates against released v0.2.5: M5 Ultra A/B pack

> **Status: not ready for testers.** Commit `76ac395` passed all 31 correctness checks on an M6 (33 launches, no timed runs). The script has changed since then: it now handles chips where v0.2.5's two verify paths give different text, and it can test M5 Ultra's 8,192-token prompt chunks on other chips. The new script has passed its self-test and a simulation, but not yet a real run. The pack has never run on an M5 Max or M5 Ultra.

This pack answers one question first: **does M5 Ultra decode faster with these changes, with the same output?**
Prefill comes second. No Ultra result exists yet. The candidates were chosen from M5 Max runs, which prove nothing about Ultra.

## What is compared

| Arm | App | Switches | What it does |
|---|---|---|---|
| `release` | v0.2.5, unmodified | none | the baseline |
| `off` | candidate | all v0.2.6 switches explicitly `0` | noise check: must equal `release` exactly |
| `copy` (decode) | candidate | `Q4H_CONTEXT_COPY=1 Q4H_CONTEXT_COPY_SHORT_MATCH=8 Q4H_CONTEXT_COPY_SHORT_REQUIRE_HEAD=1` | drafts repeated text from the prompt or reply instead of running the drafter |
| `decode_opt` (decode) | candidate | `Q4H_DEC_{H1,H1_SCAN256,RTG,SCHED,EH,SHEXP_FOLD,MTP_MOE,MOE_REG}=1` | 8 byte-exact GPU decode kernels & scheduling (`HC_HEAD_FAST` kept opt-in/off) |
| `wide_spread` (decode) | candidate | `Q4H_WIDE_SPREAD=1` | 6 bit-exact wide-spread decode kernels (fixed `S=8`, 32-thr `moe_reduce8`) |
| `decode_all` (decode) | candidate | `decode_opt` + `wide_spread` + `copy` | combined decode stack |
| `trim39` (prefill) | candidate | `Q4H_PF_LAST_TRIM=3` | runs the last layer only for the final ~256 prompt rows (OFF by default) |
| `kernels` (prefill) | candidate | `Q4H_PF_ROUTER_FAST=2 Q4H_PF_GDN_FAST=1` | two bit-exact prefill kernels |
| `exact4` (prefill) | candidate | `kernels` + `Q4H_PF_SHEXP_GATE_FAST=2 Q4H_PF_MHC_FAST=1` | full bit-exact prefill stack |
| `all` | candidate | `copy` + `trim39` + `kernels` | checks that they work together |

All switches default to **OFF on M5 Ultra** (and `off` explicitly sets every v0.2.6 switch to `0` so noise checks work uniformly on M6 and M5 Max as well). The released app is built from its own commit, so the baseline is the real v0.2.5.

**M5 Max evidence so far** comes from other builds of the same ideas, not from this pack:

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

```sh
git clone https://github.com/Anemll/anemll-forge.git
cd anemll-forge
git checkout BENCHMARK_BRANCH          # the branch named where you found this pack
git cat-file -e 2cddd10d9a6866db36ca75c2b5229456f161a89f || git fetch origin qwen4-35B
git status --short research/qwen4      # must print nothing
```

Use a full clone. A shallow or single-branch clone may lack the baseline commit.

## Check the model files

The script finds the folder your app uses. To choose it yourself, set the variable below; keep it set for every later command.

```sh
export ANEMLL_FORGE_DATA_DIR="/path/to/weights"     # the folder with small_weights.bin
SUMS="$PWD/research/qwen4/v026_ab/model.sha256"
( cd "$ANEMLL_FORGE_DATA_DIR" && shasum -a 256 -c "$SUMS" )
```

All five lines must say `OK`. This reads 27 GB, so do it before benchmarking, not during it. The script itself checks only the file sizes.

## Run it

```sh
cd research/qwen4/v026_ab
OUT="$HOME/forge_ab_$(date +%Y%m%d_%H%M%S)"         # always a new folder

python3 ab_pack.py selftest                         # the comparer must catch planted errors
python3 ab_pack.py preflight                        # reads the machine state only
python3 ab_pack.py build   --out "$OUT"
python3 ab_pack.py verify  --out "$OUT"             # 38 to 40 launches; stop here unless it ends with QUALIFIED
python3 ab_pack.py bench   --out "$OUT"             # decode, 90 launches
python3 ab_pack.py bench   --out "$OUT" --suite prefill   # 90 launches
python3 ab_pack.py margins --out "$OUT"             # optional, 128 launches, see below
python3 ab_pack.py report  --out "$OUT"
```

On an M6, the two builds took 41 seconds each and an earlier 33-launch `verify` took 7 minutes. Nothing has been measured on an M5 Ultra. `--minutes N` stops launching after N minutes and keeps the results so far.

`python3 ab_pack.py short --out "$OUT" --minutes 25` does the builds, a reduced correctness pass, 4 decode rounds and the report (about 53 launches). Use it to check that the pack works.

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

v0.2.5 checks drafts in two ways: **chained** on the GPU (normal use) and **unchained** (after position 6,144, or while logging drafts). On an 80-core M5 Ultra these two paths gave different text on `c11` with nothing else changed ([#24](https://github.com/Anemll/anemll-forge/issues/24)). So each path is compared with v0.2.5 on the same path.

| Check | Status |
|---|---|
| Generated token IDs (64-bit hash), token count, draft counts | `off` must match a normal v0.2.5 run. Every other arm must give the same tokens; its draft counts may differ |
| Values fed to the output head, for every generated token | Exact bytes. `off` against v0.2.5. `copy` against the same drafts sent through v0.2.5's own verify step. `trim39` and `all` with one token at a time |
| Full-vocabulary logits at 192 prompt positions | Exact bytes, for `off` and `kernels` |
| How far token scores move when the draft count changes | Measured for `copy`, next to v0.2.5 with 5 drafts instead of 7. No pass limit |
| Passkey in long prompts | Checked |
| Finite, nonzero, non-repeating data and correct row alignment | Checked, with planted errors in `selftest` |
| `copy` rows on a prompt where v0.2.5's two paths differ | **Gap**, unless nothing was copied. The report lists it, and that prompt's `copy` timing is not counted |
| The released two-stage output head | **Gap.** It is an approximation in v0.2.5. The checks read its input, not its error |
| Full-vocabulary logits for `trim39` at prompt positions | **Gap.** The hook reads rows the trim skips, and turns the trim off |
| Quality on public test sets, sampling, follow-up turns, images, the KV8 format, contexts over 32K | **Gap.** Not tested |

**Matching token hashes prove the same text, not the same logits.** Only the byte comparisons say something about the numbers, and only for the positions they cover.

`verify` ends with one of two results:

- **QUALIFIED**: every planned comparison passed. Any gap from the table is named.
- **NOT QUALIFIED**: something failed or is missing. Send the report anyway, but do not quote its timings.

M5 Ultra reads prompts in chunks of 8,192 tokens, other Macs in 4,224. `verify --chunk 8192` tests the Ultra size on another chip. It checks correctness only.

## How speed is judged

- Each launch runs the prompt twice and times the second run.
- Order is counterbalanced: every order also runs in reverse, and the starting arm rotates.
- Changes are paired within a round. The report gives the median and the range.
- "Faster" needs at least 4 rounds, the same tokens, passed correctness checks for that arm, the same direction in every round, and a median change larger than the biggest `off`-to-`release` difference.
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

One launch by hand, as the script does it (decode, `copy` arm):

```sh
env Q4H_NO_CACHE_MUTATIONS=1 Q4H_SKIP_BOOT_CACHE_VERIFY=1 MPSGRAPH_ANE_BONDED_COMPILE_MODE=1 \
    ANEMLL_FORGE_DATA_DIR="$ANEMLL_FORGE_DATA_DIR" Q4H_CONTEXT_COPY=1 Q4H_CONTEXT_COPY_SHORT_MATCH=8 \
  "$OUT/candidate/dd/Build/Products/Release/AnemllForgeMac.app/Contents/MacOS/AnemllForgeMac" \
    -hybrid_full -autoexit -no_cache_mutations -NSAppSleepDisabled YES -ane_layers 0 -moe_cache_mib 16000 \
    -kv_fmt fp16 -max_ctx 16384 -n_gen 512 -runs 2 -prompt "file:$PWD/prompts/code_edit.txt" -prompt_tokens 15808 -mtp 7
```
