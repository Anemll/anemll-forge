# ANEMLL-FORGE Qwen4-35B-A3B: ANE vs. Metal 4 GPU Execution Split

**Target Hardware:** Apple A20 Pro (`h19p`, iPhone 19,4, 12 GB UMA, iOS 27.3)  
**Engine Stack:** Standalone CoreAI ANE (`INT8`, `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`, `mode0=0`) + Metal 4.0 Hardware NAX + 8-lane `F_NOCACHE` NVMe (`LLAMA_GGML_SYMS=0`, `COREAI_SYMS=82`)  
**Default Configuration:** `4/40` trunk layers on CoreAI ANE (`chunk_00_03.aimodelc`) + `36/40` trunk layers on Metal 4 NAX GPU + `blk.40` MTP & 248K LM Head on Metal 4 GPU + `4,736 MiB` ClassLRU MoE cache (`5.75 GB` target).

---

## 1. Global Layer & Component Ownership

| Model Component | Layers / Scope | CoreAI ANE (`aneQueue`) | Metal 4.0 GPU (`eng->queue`) | CPU / NVMe |
|---|---|---|---|---|
| **Token Embed + Engram PLE** | Input (`T` tok) | — | `L00` PLE key/val projections, `L01` PLE norm/conv/gate | Token embed + 16-head PLE gather (`MAP_SHARED` mmap) |
| **Trunk Layers `L00..L02`** (3 GDN) | Dense GDN mixer | `L00..L02_t6` (decode) / `L00..L02_p64` (prefill): QKVZ, BA, Conv1D, GDN recurrence (`INT8` Mode-2) | `mHC` (attn & ffn), `comb_single`, `comb_moe_sh`, `router`, `ShExp`, Routed MoE (`256` IQ2/IQ3 experts, top-8) | 4×4 NEON FP32↔FP16 pack/unpack; ClassLRU (decode) or async 2-buf NVMe (prefill) |
| **Trunk Layer `L03`** (1 QSA) | Dense QSA mixer | `L03_qsa_in_{t6,p64}` (Q/K/V/Gate/Norm/RoPE/Idx) + `L03_qsa_out_{t6,p64}` (sigmoid gate + `O_proj`) | QSA KV append + FlashAttention (`q4h_qsa_attend*`, KV slot 0), `mHC`, `router`, `ShExp`, Routed MoE | RoPE cos/sin table fill; ClassLRU / async NVMe |
| **Trunk Layers `L04..L39`** (27 GDN + 9 QSA) | All ops | — | **100% Metal 4.0 GPU:** `mHC`, GDN/QSA projections, Conv1D, GDN recur/chunk16, QSA KV (slots `1..9`) & FlashAttention-2, `router`, `ShExp`, Routed MoE | ClassLRU miss pread (decode) or 2-buf sequential NVMe prefetch (prefill) |
| **Final LM Head** (`248K` vocab) | Output logits | — | **100% Metal 4.0 GPU:** `output.weight` (`MAP_SHARED` mmap) + 2-stage GPU argmax | Top-5 extraction (when `last_only`) |
| **MTP Draft Layer (`blk.40`)** | Speculative draft & KV catchup | — | **100% Metal 4.0 GPU:** `eh_proj`, `mHC`, QSA (KV slot 10), `router`, `ShExp`, dedicated `216 MiB` (`128`-slot Q4_K) MoE, **73K Q4_0 SoA Draft Head** (`81 MiB` `MAP_SHARED`) | `m4_mtp_fill_eh_in_cpu` concat of `[embed(tok), hidden_h]`; rare MTP miss pread |

> **Configurable ANE Depth:** `Qwen4HybridSession.interleavedChunkIndices(aneLayers:)` supports `4..40` ANE layers in 4-layer chunks. `4/40L` (`chunk_00_03`, ~`328 MB` footprint) is the default sweet spot on 12 GB iPhones because it keeps `4,736 MiB` free for ClassLRU (~`96%` hit rate) while keeping thermals `nominal`.

---

## 2. Decode Path (MTP5 Speculative Decode Cycle)

Each speculative decode cycle in `Qwen4HybridSession.decodeCycleMtp5` runs **4 phases**: **Draft → Verify → Commit → Catchup**.

### 2A. Draft (`m4_mtp_draft_t1`, `T = 1`, 1–5 tokens/cycle)
- **ANE Usage:** **0%** (deliberately kept off ANE to avoid ~`250+ MB` of extra ANE bundle RAM and cross-queue sync latency on `T=1`).
- **Confidence-Gated Early Exit:** Drafts `d0`, then up to `d1..d4` while `top1 - top2 logit margin >= 0.6` (`minMargin`).
- **Metal 4 GPU (`2` command buffers per draft token, `~1.5–2.5 ms/draft`, `~7.8–14 ms/cycle` warm):**
  1. **CB1 (Attention + Router):** `eh_proj` (F16) → `mHC(attn)` → `attn_q/k/v` (`mv_t1`) → `qsa_prep_q/kv` → `qsa_attend_gate` (GPU QSA KV slot `10`) → `attn_output` → `comb_single` → `mHC(ffn)` → `router_vec` + `router_topk`.
  2. **CB2 (Fused MoE + 73K Draft Head):** On `blk.40` SLRU hits (`~90–99%` in dedicated `216 MiB` Q4_K slab), executes `ShExp` + `MoE` (top-8) + `comb_moe_sh` + **73K Q4_0 SoA Draft Head** (`~0.77 ms`) + 2-stage GPU argmax + top-2 margin in **one single CB** (on miss, 8-lane `F_NOCACHE` pread loads missing experts into `mtp_slru` first).

### 2B. Verify (`forwardTrunkHybrid`, `T = 2..6`, `[lastTok, d0..d{k-1}]`)
- **CPU Setup:** `q4h_snapshot_seq` + `q4h_embed_and_ple_gather` (embed + 16-head PLE) + `q4h_fill_rope_fp16` (`T <= 6`).
- **Layers `L00..L02` (3 GDN — Interleaved GPU ↔ ANE ↔ GPU):**
  1. **GPU `q4h_m4_hybrid_ane_pre`:** `comb_moe_sh(il-1)` + `PLE(L00/L01)` + `mHC(attn)` → CPU packs `cur` into `s6.cur` (FP16).
  2. **CoreAI ANE (`L00..L02_t6` on `aneQueue`, `~4.0 ms/cycle` total for 3 layers):** Computes full GDN block (`QKVZ`, `BA`, Conv1D, 6-step recurrence) and writes `gdn_out` + zero-rollback outputs (`conv_all`, `new_rec`, `kh_out`, `vh_out`, `bg_out`).
  3. **GPU `q4h_m4_hybrid_ane_post`:** CPU unpacks `gdn_out` → GPU `comb_single` + `mHC(ffn)` + `router` → CPU ClassLRU lookup (async 8-lane `F_NOCACHE` pread on misses) → async GPU `ShExp` + grouped `MoE` (`grp4`).
- **Layer `L03` (1 QSA — ANE In → GPU Attend → ANE Out → GPU MoE):**
  1. **GPU `ane_pre`** → **CoreAI ANE `L03_qsa_in_t6`** (`~0.6 ms`) produces `q, k, v, gate, idx_q, idx_k`.
  2. **Metal 4 GPU `q4h_qsa_attend`** (`~0.2–0.6 ms`) packs Q/K/V into ANE QSA KV slot `0` and runs decode attention.
  3. **CoreAI ANE `L03_qsa_out_t6`** (`~0.5 ms`) applies sigmoid gate + `O_proj` → **GPU `ane_post`** (`ShExp` + ClassLRU `MoE`).
- **Layers `L04..L39` (36 layers = 27 GDN + 9 QSA — 100% Metal 4 GPU + NVMe ClassLRU, `~45.8 ms/cycle` warm on C11):**
  - Executed in one C++/ObjC++ loop (`q4h_m4_hybrid_run_gpu_layers`, `T = 2..6` function-constant specialized `simdgroup MMA` kernels):
    - **27 GDN layers:** `mHC` → `qkv_gate` + `ba` → `gdn_save_qkv` (rollback backup) → `gdn_conv` → `gdn_recur` (saves `gdn_step_kvbg`) → `gdn_norm_gate` → `ssm_out` → `comb` → `mHC` → `router` → async `ShExp` + ClassLRU `MoE`.
    - **9 QSA layers:** `mHC` → `q/k/v` → `qsa_prep_q/kv` → `qsa_attend_gate` (KV slots `1..9`) → `attn_output` → `comb` → `mHC` → `router` → async `ShExp` + ClassLRU `MoE`.
- **Final LM Head (`q4h_m4_hybrid_trunk_finish` — 100% Metal 4 GPU, `~6.1 ms/cycle`):**
  - `comb_moe_sh(L39)` + full **248K vocab** `output.weight` projection across all `T` verify tokens + 2-stage GPU argmax → returns `tgtPreds[0..<T]`.

### 2C. Post-Verify Zero-Rollback Commit & MTP Catchup (`~1.2 ms/cycle`, 100% GPU/CPU)
- **ANE GDN Commit (`commitGdnT6` → `q4h_commit_gdn_rec_gpu`, GPU):** Reconstructs exact `nAcc` state from `L00..L02` `conv_all` + `kh/vh/bg` into ping-pong `convState`/`recState` without re-running ANE (`~0.3–0.8 ms`).
- **GPU GDN + PLE Commit (`q4h_m4_hybrid_commit_gpu_gdn`, GPU):** Commits `nKeep = nAcc + 1` tokens across all 27 GPU GDN layers + `L01` PLE history (`~0.4 ms`).
- **MTP KV Catchup (`q4h_m4_hybrid_mtp_catchup`, GPU, `~0.4 ms/cycle`):** Appends `nAcc` accepted draft tokens into `blk.40`'s QSA KV cache (`eh_proj` + `mHC` + `k/v` + `qsa_prep_kv` only — skips attention & MoE).

### 2D. Measured Warm Decode Split (C11 `n=128`, `4,736 MiB` SLRU, `50.1 tok/s`, `70.4 ms/cycle`)
| Stage | Engine | Time / Cycle | Share |
|---|---|---:|---:|
| `L00..L02` GDN + `L03` QSA dense mixers | **CoreAI ANE** (`5` calls/cyc) | `5.1 ms` | `7.2%` |
| `L00..L03` Pre/Post/QSA-Attend + MoE | **Metal 4 GPU + NVMe** | `4.6 ms` | `6.5%` |
| `L04..L39` (36L dense + ShExp + MoE, `95.8%` SLRU hit) | **Metal 4 GPU + NVMe (`14.7 ms` I/O)** | `45.8 ms` | `65.1%` |
| Final 248K LM Head + Argmax | **Metal 4 GPU** | `6.1 ms` | `8.7%` |
| `blk.40` MTP5 Draft + Catchup | **Metal 4 GPU** | `7.8 ms` | `11.1%` |
| Zero-Rollback Commit + PLE | **Metal 4 GPU / CPU** | `1.0 ms` | `1.4%` |

*(Fallback `T=1` non-MTP decode runs the exact same Verify trunk path with `T=1`: ANE `t6` padded on `L00..L03`, GPU `mv_t1` kernels on `L04..L39`.)*

---

## 3. Prefill Path: 2K (`~2,100–3,236` tok) and 4K (`~4,067–4,150` tok)

Both 2K and 4K (`n_tokens >= 512`) run **Single-Pass Borrowed-SLRU Sequential Prefetch** (`use_seq_pf = true`, `step_cap <= 4,224`, 1 pass, zero ClassLRU lookups):
- **Zero-Spike Memory Borrow (`q4h_m4_hybrid_prefill_begin` / `end`):** Borrows `2 × pf1 (660 MiB) + scr_arena` from the tail of `eng->slru_mem`, invalidating `8–11` tail SLRU layers, then immediately reclaims them with `MADV_FREE_REUSABLE` at `prefill_end` (`avail` stays `3.1–6.6 GB`).
- **Async 2-Buffer NVMe Streaming (`10.0 GB` total):** 8-lane `F_NOCACHE` pread streams all 256 experts of layer `il+1` (`~250 MiB/layer`) into ping-pong `pf_slots[(il+1)&1]` while ANE + GPU compute layer `il` → **`io = 0 ms` stall** in both 2K and 4K.

### 3A. Layers `L00..L02` (3 GDN — True 2-Half `ANE ‖ GPU MoE ‖ NVMe` Parallel Overlap)
Active whenever `use_seq_pf && T >= 1024 && !L.isQSA` (**both 2K and 4K**). Splits `T` at `tMid = ((T / 2) / 64) * 64`:
1. **GPU `ane_pre`:** Runs `comb_moe_sh(il-1)` + `PLE(L00/L01)` + `mHC(attn)` across all `T` tokens.
2. **Half 0 `[0..tMid)` — CoreAI ANE (`L00..L02_p64`):** Executes `64`-token blocks double-buffered (`s128`/`s128Alt`) on `aneQueue`, overlapping 4×4 NEON pack/unpack on CPU with ANE execution.
3. **Half 0 — Metal 4 GPU (`q4h_m4_hybrid_ane_post_half`, `is_first_half=true`):** Runs `comb_single + mHC(ffn) + router`, waits for `pf_slots[il&1]`, bucket-sorts `tMid × 8` expert pairs into 32-token NAX tiles, and commits **`ShExp + NAX MoE (Half 0)` asynchronously** on `eng->queue`.
4. **Concurrent Hardware Execution:** While **Metal 4 GPU** runs `ShExp + NAX MoE (Half 0)`, **CoreAI ANE** simultaneously executes **`L00..L02_p64` (+ `t6` tail) for Half 1 `[tMid..T)`** on `aneQueue`!
5. **Half 1 — Metal 4 GPU (`q4h_m4_hybrid_ane_post_half`, `is_last_half=true`):** Starts NVMe prefetch for `il+1`, executes `ShExp + NAX MoE (Half 1)`, and fuses `comb_moe_sh(T) + mHC(il+1, attn)` when `il+1` is an ANE layer.

### 3B. Layer `L03` (1 QSA — Double-Buffered `ANE ‖ GPU FlashAttention-2` Pipeline)
Runs in `64`-token blocks (`s128` & `s128Alt`):
- **CoreAI ANE `L03_qsa_in_p64` (block `bi`)** executes on `aneQueue` **concurrently** with **Metal 4 GPU `q4h_qsa_attend_async` (block `bi-1`)** (`qsa_prefill_attn_mma`, 8-token/TG NAX `M=16` FlashAttention-2).
- **CoreAI ANE `L03_qsa_out_p64` (block `bi-1`)** runs gating + `O_proj` while GPU executes `qsa_attend` for block `bi`.
- **Metal 4 GPU `ane_post`** then runs `comb_single + mHC + router + ShExp + NAX MoE` across all `T` tokens and starts NVMe prefetch for `L04`.

### 3C. Layers `L04..L39` (36 layers = 27 GDN + 9 QSA — 100% Metal 4 NAX GPU ‖ Async NVMe)
- **Dense Projections (`qkv_gate`, `ssm_out`, `q/k/v/o`, `ShExp`):** Metal 4 NAX `q4_mm_nax_*` (`128×64` tiles, `T >= 24`, reading `MAP_SHARED` `dense_bufs`).
- **mHC Mixing:** `m4_hc_down_q8_nax` + `m4_hc_up_mix_q8_nax` (`64×64` NAX, `~11.2 ms/call` at 3.2K).
- **27 GDN Layers:** `gdn_conv_par` + `gdn_recur_chunk16_kernel` (16-token WY-transform parallel chunks) + `gdn_norm_gate` (`~80.0 ms/layer` total trunk at 3.2K).
- **9 QSA Layers:** `qsa_prep_q_kernel` (packs `[2, T_pad8, 8, 256]`) + **8-token/TG Metal 4 NAX `M=16` FlashAttention-2 (`qsa_attend_prefill_kernel`, `38.8 ms/layer` at 3.2K)** (`~92.6 ms/layer` total trunk at 3.2K).
- **Routed MoE (all 36 layers):** Bucket-sorted 32-token NAX GEMM (`pso_moe_gu_nax` + `pso_moe_down_nax` + `pso_moe_reduce8_f16`), reading directly from ping-pong `pf_slots[il&1]` (`~42 ms/layer` incl. `ShExp` at 3.2K).

### 3D. Final LM Head & MTP Prefill Catchup (100% Metal 4 GPU)
- **LM Head (`last_only = true`):** Projects only the final prompt token through 248K `output.weight` + argmax (`~58 ms`), and saves all `T` hidden states into `eng->buf_ple_key`.
- **MTP KV Catchup:** Populates `blk.40` QSA KV cache in `64`-token GPU sub-batches (`~68 ms` at 3.2K).

### 3E. 2K vs. 3.2K vs. 4K Prefill Comparison

| Metric | UI 2K Prefill (`~2,100` tok) | Bench 2K (`3,236` tok) | Bench 4K (`4,067` tok) |
|---|---|---|---|
| **Single-Pass `step_cap`** | `2,112` (1 pass) | `3,264` (1 pass) | `4,096` (1 pass) |
| **Borrowed SLRU Arena (`2×pf1 + scr`)** | `~1,090 MiB` (`inv ~8L`) | `1,308.6 MiB` (`inv 10L`) | `~1,475 MiB` (`inv 11L`) |
| **ANE Calls (`L00..L03`, `p64` + `t6`)** | `~175–190` calls | `280` calls (`~102 ms` active) | `345` calls (`~135 ms` active) |
| **2-Half `ANE ‖ GPU MoE` (`L00..L02`)** | Active (`tMid ≈ 1,024`) | Active (`tMid = 1,600`) | Active (`tMid = 2,048`) |
| **NVMe Expert Streaming (`10.0 GB`)** | `~3.1s` floor (`io = 0 ms`) | `~3.1s` floor (`io = 0 ms`) | `~3.1s` floor (`io = 0 ms`) |
| **GPU QSA FlashAttention-2 (`O(T^2)`, 9L)** | `~18 ms/L` (`~160 ms`) | `38.8 ms/L` (`~349 ms`) | `~61 ms/L` (`~550 ms`) |
| **GPU Trunk vs. MoE Split (cool)** | Compute-light (closer to NVMe floor) | `trunk = 3,202 ms`, `moe = 1,730 ms`, `io = 0` | `trunk = 5,429 ms`, `moe = 2,874 ms`, `io = 0` |
| **Measured Throughput (cool/warm)** | ~`480–540 tok/s` | **`580.3` cold / `598.7 tok/s` warm** | **`539–590+ tok/s`** cool (`445` after 4× 2K) |

*(Note: Short prompts `< 192` tokens, such as `C11` 62 tok, skip `use_seq_pf` and borrow — they run `L00..L03` on ANE `p64`/`t6` and `L04..L39` via ClassLRU with zero-eviction admission into empty slots only.)*

---

## 4. Key Source References
- Orchestration, ANE `p64`/`t6` dispatch, 2-half overlap, MTP5 loop: `research/qwen4/ios_qwen4_verify/Qwen4PhoneVerify/HybridEngine.swift`
- Metal 4 NAX trunk, `m4_mtp_draft_t1`, `m4_mtp_kv_catchup`, borrowed-SLRU prefill, `ane_pre`/`ane_post_half`: `research/qwen4/m6_ane/q4_metal4_full.inc.mm`
- Metal 4 NAX dense/GDN/QSA 8-token FlashAttention-2 shaders: `research/qwen4/m6_ane/q4_dense_kernels_src.h`
- Core engine, ClassLRU, ANE QSA 8-token NAX attention (`qsa_prefill_attn_mma`), PLE mmap: `research/qwen4/m6_ane/qwen4_m6_hybrid_engine.mm`
