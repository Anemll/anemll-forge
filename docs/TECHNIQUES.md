# Techniques and limitations

This guide interprets the imported experiments, not a new hardware validation. Dates, chip, tensor shapes, compiler, and runtime matter. Treat placement boundaries as observations for the tested stacks, not permanent architectural guarantees.

## Compression that preserves the ANE path

Vector LUT quantization stores one index for several weights along output channels. A 2×16 codebook uses a four-bit index for two weights: nominally two bits per weight, excluding codebook/scales. The research found vectors up to width 16 and codebooks up to 256 total values on the tested paths. Per-group vector LUTs and vectors along input channels lost ANE placement. Scalar per-group LUTs had different behavior.

At fixed index width, wider vectors mainly improve accuracy per bit or reduce storage. The reported M6 bandwidth benefit saturated below roughly two bits per weight; M5 Max did not show the same decode speedups. Do not equate compression ratio with end-to-end speedup. [Original vector-LUT investigation](history/VECTOR_LUT_README.md), [M6 comparison](../RESULTS_M6_INT8.md).

Per-output-channel scaling normalizes weights before fitting a shared codebook. GPTQ uses calibration activations to compensate rounding error. Online block Hadamard rotations spread difficult input directions, but their placement and cost must be measured with the full graph. Mixed-bit plans allocate more precision to sensitive matrices; WikiText and in-domain chat/code sensitivity are not interchangeable. [Quantization notebook](../QUANTIZATION_NOTES.md).

## Accuracy is more than weight SNR

The early experiments found that MLP quantization dominated aggregate error, especially in later layers. Low-rank residual correction helped DeltaNet projections much more than the two-bit MLP. Block reconstruction keeps indices fixed and trains LUT entries/scales, optionally low-rank factors, against a reference stream with held-out selection.

These are candidate techniques, not universal prescriptions. The historical best export, bit plan, calibration rows, and reference trace are not included here. A generic all-two-bit MLP run does not reproduce the published mixed-bit measurements. Maintain distinct calibration and evaluation datasets and report tail errors and top-1 agreement alongside mean KL/perplexity.

## Numerical bugs can hide behind fluent output

The DeltaNet investigation isolated errors by feeding each chunk the correct reference input and exposing intermediate tensors. Cosine similarity alone missed magnitude errors; a fluent whole-model output did not establish correctness.

- Native fp16 softplus overflowed on the tested ANE path. Stable `relu(x) + log(1 + exp(-abs(x)))` avoids that expression's overflow.
- Native SiLU had substantial relative error for small activations. The retained recipe uses `0.5*x*(1+tanh(x/2))` in DeltaNet and MLP. Writing `x*sigmoid(x)` alone was fused back to native SiLU by the compiler.
- Small recurrent-state products encountered fp16 subnormal loss. Scaling q and v, with the corresponding squared factor in normalization epsilon, improved parity on the tested model.
- MLP down-projection input scaling was **rejected**: static and dynamic variants overflowed or corrupted outputs. Do not copy earlier notebook recommendations without reading the later results.

The imported notes report `ane7i` trace perplexity 2.426 against a same-weight PyTorch value of 2.428, and top-1 agreement 0.965 on a separate 2K-token row. These are different evaluations, not a single accuracy score. [Numerical investigation and final recipe](../ANE_DELTANET_NUMERICS.md).

## Graph compilation and state management

The runtime uses chunked execution, lazy DeltaNet updates, and host-managed KV buffers. A successful build or `CPU_AND_NE` setting does not establish ANE placement: the framework can fall back. Capture placement and check timing/memory behavior.

Core ML and Core AI use different lowering pipelines. The Core AI port replaced a chained inverse formulation with forward substitution, changed RMSNorm scaling, and retained KV writes on the host because particular in-graph update expressions lost placement. Large attention windows used blocked softmax with a global maximum and combined numerator/denominator; independently normalized blocks would be incorrect.

A later M6 study (October 2026) kept the ANE placement while restoring a closed-form solve. The chunkwise DeltaNet form (WY representation and UT transform, explained in [Songlin Yang, "DeltaNet Explained (Part II)"](https://sustcsonglin.github.io/blog/2024/deltanet-2/)) needs `(I + N)^-1` for a strictly lower-triangular block matrix; that post computes it by forward substitution and reads it as a sum over paths. Because no path in an 8-row block is longer than 7, `(I + N)^-1 = (I - N)(I + N^2)(I + N^4)` exactly, written with broadcast multiply-reduce products instead of a matmul chain (which the ANE compiler rejected). It also used a native depthwise conv for the causal conv1d and narrower attention blocks (2048 rows for verify, 4096 for prefill), because op count and on-chip working set, not arithmetic or KV bandwidth, set the cost of these parts. Narrower blocks multiply ANE compile time, so block width trades runtime against first-start compile. [M6 compute acceleration](research/M6_COMPUTE_ACCELERATION_2026-10-03.md).

Core ML multifunction packages reduced disk duplication without achieving the same runtime weight sharing observed in Core AI. Later Core AI measurements used multiple verify/prefill/context entries in one package, a native Swift bridge with reusable buffers, and a compiler mode selecting a bonded variant. These techniques depend on SDK/runtime behavior and must be revalidated on supported public tooling. [Core AI notebook](../COREAI_PORT_NOTES.md), [multifunction memory investigation](../FEEDBACK_ANE_MULTIFUNCTION_MEMORY.md).

## Observations versus architectural hypotheses

Placement checks, numerical comparisons, and latency measurements support claims about the tested execution path. Patent diagrams and compiler strings help form hypotheses; they do not identify the exact physical implementation in a chip. In particular, a measured 256-value codebook boundary is not proof of a 256-byte SRAM. Preserve this distinction in public explanations.

Keep failed experiments when they isolate a useful constraint, but record the version, reproduction command, expected failure, and whether later work superseded it. Never promote a CPU fallback parity result into evidence of ANE numerical correctness.

## DFlash2 is part of the fast release

The target verifier runs an anchor plus seven DFlash2 proposals as a T=8 batch. It commits only the accepted prefix and uses the target's logits for rejection/continuation. Speed depends on acceptance as well as graph latency, drafter scheduling, context updates and prefill. Nominal compression or eight verifier rows does not imply an eightfold speedup. The intended release includes the exact matching Core AI drafter; plain decoding isolates target behavior for diagnostics. See [the algorithm, compatibility contract and caveats](SPECULATIVE_DECODING.md).

---

## Qwen4-35B-A3B Hybrid Metal 4 NAX & Resident GPU Techniques (`v0.2.1–v0.2.5`)

On the `qwen4-35B` branch, Qwen4-35B-A3B (56.4B total params: 35.9B sparse MoE + 20.5B Engram PLE + 30 Gated DeltaNet layers + 10 QSA sparse-attention layers + `blk.40` MTP drafter) runs across Apple Silicon iPhones, iPads, Vision Pro, and Macs using a hybrid **CoreAI ANE + Metal 4 NAX / Metal GPU + CPU Accelerate (SME2/AMX) + 8-lane NVMe SSD / Resident MoE** runtime.

### Key techniques validated in `v0.2.4–v0.2.5`

- **Metal 4 NAX INT8 Matrix-Unit Prefill (`Q4H_I8_PREFILL=7` default at `T >= 2048`, `15` opt-in):** Quantizes prefill activations and weights per row and 128-input group to INT8 on Apple10+ NAX `matmul2d` (routed MoE experts, dense projections, hyper-connection mix; FP32 router preserved by default), with pre-checked OOM fallback to FP16 MoE (`median KL 0.0009`, `+15–57%` prefill). [M6 optimization study](../research/qwen4/M6_C_OPTIMIZE.md).
- **Two-Stage 1-Bit Hadamard Output Head (`Q4H_HEAD1B=1`):** Precomputes a `65.6 MB` 1-bit FWHT shortlist at load and rescores the top-1,024 candidates against exact `Q5_K` weights (`lm_head` `2.68 → 0.65 ms` verify on M6; `2,048/2,048` exact verify match; full logits rebuilt lazily on demand).
- **GPU-Chained Speculative Decode (`Q4H_GPU_CHAIN=1`) & GPU-Gated Early-Exit MTP (`Q4H_MTP_EARLY` + `Q4H_MTP_GATE`):** Evaluates accept/reject, rollback, 3-bucket exact KV catch-up, and draft step 0 directly on GPU below `6,144` tokens (with automatic sparse `draft_index` continuity across the `6,144` fallback boundary and full async CB draining across multi-turn transitions), and stops low-margin draft steps inside one command buffer with chip-tuned margins (`1.4/2.8` NAX Ultra, `1.4/3.0` M6, `1.2/2.8` M1 Max). Enabled by default on tested resident Macs (`M1/M3/M4/M5/M6`; `M2` opt-in).
- **Batch 2A Fused GDN Decode (`Q4H_GDN_CONV_FUSE=1`) & Concurrent Verify (`Q4H_RESIDENT_CONC=1`):** Fuses the 4-tap causal `conv1d + SiLU` into the decode recurrence kernel (`gdn_conv_recur_fused_kernel`) while overlapping state backup with `gdn_norm_gate_inplace_kernel`, removing 30 full-GPU barriers/cycle (`+1.1%` M5 Ultra, `+0.4%` M5 Max). Concurrent resident verify scales monotonically with GPU core width (`+2.3%` 12c M6 → `+5.7%` 40c M5 Max → `+9.1–9.3%` 80c M5 Ultra).
- **Top-512 Block-4 Sparse QSA + `m3u_opt` on Non-NAX Apple Silicon, A17 Pro AMX Offload & `< 36 GB` Residency Guard:** Extends native sparse QSA (`Q4H_M3U_QSA_SPARSE` + deterministic sorted selection `Q4H_QSA_SORTED`), pipelined-12 GDN, fused split MoE (`m3u_banked_f16` on SLRU devices), and (macOS) dequant-once MPS FP16 dense prefill across Apple M1/M2/M3/M4/A17 Pro/A18 (`2.3–3.0×` 18K prefill and up to `5.6×` post-18K decode on 24 GB M4 Pro; **`2.11×` (`+111.3%`) 4K prefill `106.3 → 224.6 tok/s`** with `Q4H_A18_AMX=1` and **`2.26×` (`+125.9%`) warm `c11` `6.25 → 14.12 tok/s`** on 8 GB iPhone 15 Pro Max A17 Pro with `-128 MiB` compensated `1920 MiB` SLRU + `HEAD1B` + zero-RAM `v0.2.5` decode kernels), while gating the `13.3 GiB` persistent `MTLResidencySet` (`Q4H_M3U_RESIDENCY`) to `>= 36 GB` Macs to prevent wired-RAM decode thrashing (`95 → 20 tok/s`) on 24 GB systems. On 12 GB iOS NAX, promoting M5/M6 NAX prefill + layout on iPhone 17 Pro (`A19 Pro`) boosted `4K` **`+21–22%` (`449.6 → 544.8–550.4 tok/s`)** and `16K` **`+31.0%` (`395.3 → 517.7 tok/s`, `comp=0 MB`)**, and `ios_decode_opt` boosted iPhone Duo (`A20 Pro`) cold `c11` **`+16.0%`** (`25.36 → 29.43 tok/s`, `CPU -22%`, bit-exact) and warm `med_cyc` `-3.6 ms`.
- **Wide-GPU Chunk & Kernel Guards:** `8K` resident prefill chunks (`Q4H_RESIDENT_PF_CAP=8192`) gated to NAX Ultra `>= 64 GiB` (`+4.2–6.7%`, halving 64K chunks `16 → 8` while keeping `4224` on M5 Max for SLC fit), `Q4H_HC_VROW` capped at `T <= 2` on wide NAX (`-0.42..0.62 ms` at `T=4`), `Q4H_DENSE_NSG=8` on NAX Ultra, `Q4H_M6_LAYOUT=1` on M5 Max/M6, and macOS CLI App Nap suppression.
- **Negative Boundaries Preserved:** 512-TG prefill GDN (`Q4H_GDN_PIPE12_W16`) and 256-TG decode GDN (`Q4H_GDN_REC_W8`) regressed wide-GPU latency (kept opt-in), and enabling resident-decode optimizations on 8 GB MacBook Neo (`A18 Pro`) doubled SSD prefill reads and broke 4K passkey recall (`resident_decode_opt=false` retained).

Full `v0.2.5` technical write-up, hardware-guard matrix, and rejected experiments: **[`research/qwen4/V025_OPTIMIZATIONS.md`](../research/qwen4/V025_OPTIMIZATIONS.md)** · **[`docs/RELEASE_NOTES_v0.2.5.md`](RELEASE_NOTES_v0.2.5.md)**.
