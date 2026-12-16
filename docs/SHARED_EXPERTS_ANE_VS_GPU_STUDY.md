# Shared Experts on Apple A20 Pro (`h19p`): GPU vs. 40L ANE vs. Adaptive Runtime Switching

**Date:** December 16, 2026  
**Device:** Physical Apple A20 Pro (`iPhone19,4` / `h19p`, AlexDuo, 12 GB unified RAM, iOS 27.x, `aneBondedCompileMode=2`)  
**Model & Runtime:** Qwen4-35B-A3B (`56.4B` total params: `35.9B` sparse MoE + `20.5B` Engram PLE), `KV8` KV cache, `48K` context, `MTP5` speculative decoding, Anemll Forge `v0.2.1` (`qwen4-35B`)

---

## Executive Summary

Short 5–15 second mobile chat benchmarks (`128–256` tokens) favored **GPU Shared Experts** on Apple A20 Pro (`h19p`) because GPU ShExp unlocks chained Metal trunks (`chain_gpu_trunk`) and peaks at **`33–55 tok/s` (`72–84 ms/cycle`)**.

However, in real multi-minute **Local Agent** and **OpenAI Server Mode (`pi`)** workloads (`2,000–5,000` output tokens per turn, `16K–48K` context), **GPU Shared Experts consistently hit a sharp `3.10×` GPU clock cliff at `t ≈ 27–35 seconds`** — even while `ProcessInfo.thermalState` still reported **`nominal`**. Pure GPU LM-head latency (`head_ms`) snapped cleanly from **`5.7 ms` → `17.7 ms`** (`exact 3.10×`), collapsing sustained decode from `~30 tok/s` to **`10–15 tok/s`**.

Shifting the 40 Shared Expert layers off the GPU onto the dual bonded **CoreAI ANE (`Mode-2 INT8`)** reduces GPU power draw below iOS CLPC's short-term power ceiling, delaying the `17.7 ms` floor **~4× longer (`35s → 150s`)**. By combining both backends into a **zero-reload Adaptive GPU → 40L ANE Shared Expert switcher** (`< 1 µs` runtime toggle between MTP cycles, zero KV reset):

- **Short bursts (`≤ 500 tok`, `0–15s`):** Run **100% on GPU ShExp** — **`33.3 tok/s`** (`250`-tok C11) and **`39.4 tok/s`** (`t=10s`), matching Static GPU and beating Static 40L ANE by **~20%**.
- **3-Minute sustained decode (`0–180s`):** Generates **`4,260 tokens` (`23.9 tok/s` avg, `thermal: nominal` all 180s)** vs. **`2,760 tokens` (`15.5 tok/s` avg, hit `thermal: fair` at `t=40s`)** for Static GPU — **`+54%` more tokens (`+1,500 tok`)**.
- **Fixed-token coding tasks:** Completes a **`2,000`-token** HTML5/coding turn in **`73.7s` vs. `133.6s`** (**`-60s`, `1.81×` faster**), **`2,500` tokens** in **`94.1s` vs. `165.9s`** (**`-72s`, `1.76×` faster**), and **`4,000` tokens** in **`167.4s` vs. `~253.2s`** (**`-86s`, `1.51×` faster**).
- **25K→28K long-context Server Mode (3–5 min):** Starting directly on 40L ANE ShExp delivers **`493.2 tok/s`** prefill (`25,251` tok) + **`16.4 tok/s` avg (`21.2–26.0 tok/s` code)** at `head_ms = 5.8–8.2 ms` (`thermal: nominal`, `277 MB` compressed) vs. **`10.8 tok/s`** (`286 ms/cyc`, `head_ms = 17.7 ms`, `thermal: fair`, `904 MB` compressed) on GPU ShExp (**`+52%` to `+140%` faster**).

---

## Visual Summary

### 1. Three-Minute Sustained Decode Speed (`tok/s`) & GPU Clock Proof (`head_ms`)

![Anemll Forge v0.2.1 3-Minute Sustained Decode: Adaptive GPU to 40L ANE vs Static GPU Shared Experts](images/shexp_3min_sustained_tps_and_head.png)

*(Vector SVG also available: [`shexp_3min_sustained_tps_and_head.svg`](images/shexp_3min_sustained_tps_and_head.svg))*

### 2. Fixed-Token Task Time-to-Complete & 25K–28K Long-Context Server Mode

![Fixed-Token Time-to-Complete and 25K-28K Long-Context Server Mode Comparison](images/shexp_fixed_tokens_ttc.png)

*(Vector SVG also available: [`shexp_fixed_tokens_ttc.svg`](images/shexp_fixed_tokens_ttc.svg))*

---

## Root-Cause Diagnosis: Apple A20's Three Discrete GPU P-States

To isolate the slowdown without guesswork, we added rolling 12-cycle per-stage `ms/cycle` profiling (`cycle_ms`, `trunk_gpu_ms`, `moe_gpu_ms`, `moe_io_ms`, `head_ms`, `mtp_ms`, `ane_ms`, `gpu_wall_ms`, `slru_hit_pct`) directly to `GET /health` ([`HybridEngine.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/HybridEngine.swift), [`OpenAIServer.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/OpenAIServer.swift)).

Because `head_ms` (`248K Q5_K` LM Head matvec) is a **100% pure Metal GPU kernel** with zero CPU, ANE, or SSD I/O involvement, it serves as an exact hardware clock probe. Across repeated runs on AlexDuo, `head_ms` revealed **three discrete GPU P-states** enforced by iOS CLPC long before `ProcessInfo.thermalState` leaves `nominal`:

| Apple A20 GPU P-State | Measured `head_ms` | Relative Clock | Typical `cycle_ms` | Typical Decode Speed |
|---|---:|---:|---:|---:|
| **Peak (PL2 Burst)** | **`5.7–6.0 ms`** | `1.00×` | `72–94 ms` | **`28–49 tok/s`** |
| **Mid (Sustained Warm)** | **`7.4–8.6 ms`** | `~0.72×` | `127–164 ms` | **`18–26 tok/s`** |
| **Floor (CLPC Power Clamp)** | **`17.4–18.0 ms`** | **`0.32×` (`3.10×` slower)** | `222–264 ms` | **`10–18 tok/s`** |

### Why We Know It Is Hardware/OS CLPC (Not an App Bug or Leak)
1. **Survived full process kill & relaunch:** In our `Q4H_SPIN_US=0` vs. `Q4H_WAIT_EVENT=1` A/B test, we terminated and relaunched `com.anemll.forge` (`--terminate-existing`) after a 30s cooldown. The brand-new process immediately started at `t = 10s` in **Mid P-state (`head = 8.3 ms`, `ane = 42.1 ms`)** at `thermal: nominal` and hit **Floor (`17.7 ms`)** at `t = 30s` — proving the throttled state lives in iOS CLPC / SoC power budgeting, not app state.
2. **Self-recovery after idle / Stop→Start Server:** Pausing for 20–60s refills CLPC's short-term PL2 energy bucket, which is why stopping and restarting the server briefly restored `30+ tok/s` for another ~25–30s before dropping back to `17.7 ms`.
3. **Why GPU Shared Experts hit the cliff in ~30s:** Under `6L ANE GDN + GPU ShExp`, Metal GPU runs 34 trunk layers + 40 shared expert layers + 40 routed MoE layers + LM Head + MTP5 simultaneously, burning through the ~30s PL2 GPU power budget rapidly. Offloading all 40 Shared Expert layers to the dual Mode-2 ANE keeps GPU power inside the sustained envelope.

---

## Control Experiments (Eliminating Alternative Hypotheses)

All control tests used the same 3,500-token HTML5 coding prompt on AlexDuo (`KV8`, `48K` ctx, `thermal: nominal`):

| Experiment | 90s Tokens | 90s Avg `tok/s` | `head_ms` (`t=10 → 90s`) | `ane_ms` (`t=50–90s`) | Takeaway |
|---|---:|---:|---:|---:|---|
| **GPU ShExp + `Q4H_SPIN_US=1500` (baseline)** | `1,923` | `21.3 t/s` | `5.7 → 17.7 ms` *(cliff @ 27s)* | `26–39 ms` | Hits 3.1× GPU floor at ~28s |
| **GPU ShExp + `Q4H_SPIN_US=0`** | `1,404` | `16.0 t/s` | `5.7 → 18.0 ms` *(cliff @ 30s)* | `45–48 ms` | **Worse:** CPU demotes to E-cores earlier |
| **GPU ShExp + `Q4H_WAIT_EVENT=1`** | `1,142` | `12.9 t/s` | `8.3 → 17.8 ms` *(warm start)* | `44–47 ms` | **Worse:** E-core demotion from `t=10s` |
| **GPU ShExp + `30 ms` inter-cycle sleep** | `1,025` | `11.8 t/s` | `5.9 → 17.8 ms` *(cliff @ 30s)* | `31–39 ms` | **Worse:** Still hits GPU floor + loses duty time |
| **40L ANE ShExp + `30 ms` inter-cycle sleep** | `1,239` | `14.1 t/s` | `6.2 → 11.4 ms` *(no floor)* | `48–94 ms` | Sleep demotes ANE host thread to E-cores |
| **Static 40L ANE ShExp (`pace=0`, `spin=1500`)** | **`2,410`** | **`27.7 t/s`** | **`5.7–5.9 ms` all 90s!** | **`28–37 ms`** | **Eliminates 30s GPU cliff (`42.2 t/s` @ 90s!)** |

**Conclusion from controls:** Keep `Q4H_SPIN_US=1500` and `pace=0 ms`, and use **40L ANE Shared Experts** to relieve GPU wattage.

---

## Adaptive Runtime Switcher Architecture

In [`q4_metal4_full.inc.mm`](../research/qwen4/m6_ane/q4_metal4_full.inc.mm), every layer checks `s->ane_shexp_launch != nullptr` dynamically at runtime. Calling `q4h_m4_hybrid_set_ane_shexp(...)` between MTP decode cycles toggles **GPU ShExp ↔ 40L ANE ShExp in `< 1 µs`** with **zero engine reload, zero memory reallocation, and zero KV-cache invalidation**.

```mermaid
flowchart LR
    S["New Decode Turn"] --> C{"thermal == nominal\nAND idle >= 15s\nAND pos < 12,288?"}
    C -->|"Yes (Cold Short Context)"| G["GPU ShExp Burst\n(33–39 tok/s · 73–83 ms/cyc)"]
    C -->|"No (Long Context / Warm)"| A["40L ANE ShExp\n(Peak/Mid GPU Clock)"]
    G --> T{"elapsed >= 15s\nOR (cycles >= 16 AND head_ms >= 7.5 ms)\nOR thermal != nominal?"}
    T -->|"No (Short reply finishes!)"| G
    T -->|"Yes (<1 us live switch)"| A
    A --> D["Sustained Decode\n100s Peak (5.7 ms) + 40s Mid (7.4–8.6 ms)"]
```

### Adaptive Policy Comparison (90s Pilot)
- **`proactive` (Winner — Default on Apple A20 `h19p`):** Starts fresh turns (`pos < 12K`, `idle >= 15s`, `nominal`) on **GPU ShExp**, then proactively flips to **40L ANE ShExp at `t = 15s`** (before CLPC's ~28s cliff) or earlier if post-warmup (`cycles >= 16`) 4-cycle `head_ms >= 7.5 ms` or `thermal != nominal`.
  - Verified short burst (`250`-tok C11): **100% GPU ShExp** (`sw=1`, **`33.32 tok/s`**, `head = 6.1 ms`, `ane = 14.9 ms`).
  - Verified 90s sustained (`3,500`-tok prompt): **`39.4 tok/s`** GPU burst at `t=10s` → seamless switch at `t=15s` → **`2,391 tok` (`27.0 tok/s` avg, `32.7 tok/s` at `t=90s`)**.
- **`duty` (Rejected):** Flipping *back* from ANE → GPU at `t = 40s` immediately heated the GPU (`head_ms` jumped `5.7 → 8.4 ms`) and cost ~400 tokens vs. staying on ANE.
- **`reactive` (Rejected):** Waiting until `head_ms` already degraded starts the ANE handoff with an already-depleted PL2 bucket.

---

## Full 3-Minute (`0 → 180s`) Benchmark Data

Identical `max_tokens: 6000` high-thinking coding prompt on AlexDuo (`KV8`, `48K` ctx, `Q4H_SPIN_US=1500`):

| Elapsed | **Adaptive (`GPU→ANE` @ 15s)** *(1st, cold)* | **Static GPU ShExp** *(3rd, 60s cool)* | **Static 40L ANE** *(2nd, warm 60s cool)* |
|---:|---|---|---|
| `10s` | **32.9 avg** (`29.8` rec, `GPU`, `5.7 ms`) | **34.8 avg** (`26.1` rec, `5.7 ms`) | 22.6 avg (`27.6` rec, `5.7 ms`) |
| `20s` | **28.9 avg** (`17.8` rec, `ANE`, `5.7 ms`) | 30.1 avg (`23.0` rec, `6.2 ms`) | 25.8 avg (`31.7` rec, `6.0 ms`) |
| `30s` | **27.8 avg** (`32.5` rec, `ANE`, `5.7 ms`) | 29.5 avg (`30.4` rec, `5.7 ms`) | 25.3 avg (`22.5` rec, `7.3 ms`) |
| `40s` | **30.1 avg** (`33.6` rec, `ANE`, `6.0 ms`) | 28.9 avg (`18.9` rec, **`fair`**, `11.7 ms`) | 22.5 avg (`12.5` rec, `11.1 ms`) |
| `50s` | **29.9 avg** (`19.3` rec, `ANE`, `5.7 ms`) | 25.0 avg (`9.1` rec, **`17.7 ms` floor**) | 20.2 avg (`12.2` rec, `9.7 ms`) |
| `60s` | **28.5 avg** (`22.1` rec, `ANE`, `5.8 ms`) | 22.1 avg (`9.6` rec, `17.7 ms`) | 19.1 avg (`19.6` rec, `7.3 ms`) |
| `70s` | **28.3 avg** (`37.5` rec, `ANE`, `5.7 ms`) | 20.0 avg (`8.3` rec, `17.5 ms`) | 18.0 avg (`11.4` rec, `10.8 ms`) |
| `80s` | **28.1 avg** (`22.8` rec, `ANE`, `5.7 ms`) | 19.1 avg (`17.0` rec, `17.3 ms`) | 16.8 avg (`8.2` rec, **`18.0 ms`**) |
| `90s` | **27.6 avg** (`34.0` rec, `ANE`, `5.7 ms`) | 17.9 avg (`9.4` rec, `17.8 ms`) | 16.1 avg (`15.9` rec, `17.2 ms`) |
| `100s` | **27.0 avg** (`24.2` rec, `ANE`, `5.7 ms`) | 16.9 avg (`9.3` rec, `17.6 ms`) | 16.1 avg (`13.4` rec, `18.1 ms`) |
| `110s` | **26.2 avg** (`15.8` rec, `ANE`, **`8.6 ms` Mid**) | 16.1 avg (`6.7` rec, `17.7 ms`) | 15.6 avg (`8.9` rec, `17.7 ms`) |
| `120s` | **25.3 avg** (`19.5` rec, `ANE`, `7.5 ms`) | 15.4 avg (`9.2` rec, `17.7 ms`) | 15.1 avg (`11.5` rec, `18.2 ms`) |
| `130s` | **24.9 avg** (`19.5` rec, `ANE`, `8.5 ms`) | 15.1 avg (`14.9` rec, `17.7 ms`) | 14.7 avg (`11.8` rec, `18.0 ms`) |
| `140s` | **24.6 avg** (`25.7` rec, `ANE`, `7.4 ms`) | 15.3 avg (`15.6` rec, `17.4 ms`) | 14.7 avg (`10.5` rec, `17.7 ms`) |
| `150s` | **24.6 avg** (`24.3` rec, `ANE`, `15.8 ms`) | 15.2 avg (`13.2` rec, `17.7 ms`) | 14.8 avg (`13.3` rec, `18.0 ms`) |
| `160s` | **24.4 avg** (`18.2` rec, `ANE`, **`17.4 ms`**) | 15.1 avg (`15.0` rec, `17.9 ms`) | 14.5 avg (`10.8` rec, `17.9 ms`) |
| `170s` | **24.1 avg** (`18.2` rec, `ANE`, `17.4 ms`) | 15.2 avg (`14.1` rec, `17.7 ms`) | 14.8 avg (`24.6` rec, `17.7 ms`) |
| `180s` | **23.9 avg** (`21.0` rec, `ANE`, `17.6 ms`) | 15.5 avg (`15.9` rec, `17.9 ms`) | 14.9 avg (`22.0` rec, `17.5 ms`) |
| **180s Total** | **`4,260 tok` (`23.9 t/s`)** · `nominal` | **`2,760 tok` (`15.5 t/s`)** · `fair` @ 40s | **`2,663 tok` (`14.9 t/s`)** *(warm start)* |

*(Run-order transparency: `Static 40L ANE` ran 2nd after only 60s of cooldown following Adaptive's 180s run, so its chassis started warm and hit Mid at `30s` / Floor at `80s`. When started cold in our 90s run, `Static 40L ANE` held `5.7–5.9 ms` for the full 90s and generated `2,410 tok` at `27.7 t/s` avg.)*

---

## Fixed-Token Task Time-to-Complete (`TTC`)

Interpolated directly from the 10-second measured token curves above (`~` extrapolated past 180s using each mode's final 30s steady-state rate):

| Fixed Task Size | **Adaptive (`GPU→40L ANE`)** | **Static GPU ShExp** | **Speedup / Time Saved** | **Cold Static 40L ANE** *(0–90s)* |
|---:|---:|---:|---:|---:|
| **250 tok** *(quick reply / tool call)* | **11.5 s** *(100% GPU)* | 11.2 s | ~tied (**-20% faster** than ANE) | 14.4 s |
| **500 tok** *(short code/chat)* | **20.9 s** | 20.1 s | ~tied | 22.0 s |
| **1,000 tok** *(medium response)* | **37.3 s** | 37.8 s *(cliff begins)* | -0.5 s | 40.7 s |
| **2,000 tok** *(HTML5 app / feature)* | **73.7 s** (`1m 14s`) | 133.6 s (`2m 14s`) | **`-60 s` (`1.81×` faster)** | 78.2 s |
| **2,500 tok** *(full Tetris / write)* | **94.1 s** (`1m 34s`) | 165.9 s (`2m 46s`) | **`-72 s` (`1.76×` faster)** | ~93 s |
| **3,000 tok** *(large refactor)* | **120.7 s** (`2m 01s`) | ~194.2 s (`3m 14s`) | **`-74 s` (`1.61×` faster)** | — |
| **4,000 tok** *(full 3D voxel app)* | **167.4 s** (`2m 47s`) | ~253.2 s (`4m 13s`) | **`-86 s` (`1.51×` faster)** | — |
| **5,000 tok** *(massive agent turn)* | **~216.0 s** (`3m 36s`) | ~312.3 s (`5m 12s`) | **`-96 s` (`1.45×` faster)** | — |

---

## 25K → 28K Long-Context Server Mode Stress Test

Because long-context decode (`pos >= 12K`) already imposes heavy GPU QSA attention load, Adaptive starts directly on **40L ANE ShExp**.

| Metric (AlexDuo A20 Pro, `KV8`, `48K` ctx) | **40L ANE ShExp (`pos 25.2K → 28.1K`)** | **GPU ShExp (`pos 22.1K → 25.6K`)** | Delta |
|---|---:|---:|---:|
| **Prefill (`25,251` tok cold)** | **`493.2 tok/s`** (`51.2s`, `753.5 t/s` peak) | `335.7 tok/s` (`6.9K` follow-up) | — |
| **Sustained Decode Avg** | **`16.4 tok/s`** (`2,836 tok` in `173s`) | `10.8 tok/s` (`3,471 tok` in `321s`) | **`+52%`** |
| **Code Decode Speed (`t = 180–220s`)** | **`21.2–26.0 tok/s`** | `10.5–10.8 tok/s` | **`+96% to +140%`** |
| **GPU LM-Head Latency (`head_ms`)** | **`5.8–8.2 ms`** *(Peak / Mid — never hit floor!)* | `17.7 ms` *(CLPC Floor)* | **`2.2–3.0×` faster** |
| **Cycle Time (`cycle_ms`)** | **`115–200 ms`** | `286.1 ms` | **`-30% to -60%`** |
| **Thermal State** | **`nominal`** *(entire 4 min!)* | `fair` | Cooler |
| **XNU Compressed Memory** | **`277 MB`** (`4,312 MB` free) | `904 MB` (`4,801 MB` free) | **`-627 MB`** |

---

## Unified 3-Zone Model & Future Work

Our 3-minute data also explains why `v0.1.5` observed GPU ShExp beating 40L ANE ShExp specifically under pre-heated `serious` thermal state:

1. **Zone 1 (`0–15s`, Cold Burst):** **GPU ShExp** wins (`73–83 ms/cyc`, `33–55 tok/s`).
2. **Zone 2 (`15–150s`, Sustained Active):** **40L ANE ShExp** wins decisively by keeping GPU below CLPC's sustained power ceiling (`5.7–8.6 ms` head for 140s vs. 35s on GPU, **`+54%` total tokens**, **`1.51×–1.81×` faster task completion**).
3. **Zone 3 (`> 150s` / Saturated Floor, `head_ms >= 16.5 ms`):** Once the chassis is genuinely thermally saturated at the `17.7 ms` floor, `GPU ShExp` (`220–239 ms/cyc`, `ane = 29–41 ms`) avoids ANE's `50–105 ms` E-core host wait under `40L ANE` (`242–277 ms/cyc`). A future **3-stage adaptive controller** (`GPU 0–15s → 40L ANE 15–150s → GPU if head_ms >= 16.5 ms sustained`) can harvest an additional `+10–15%` past the 2.5-minute mark.

### Source References
- Runtime switcher & rolling 12-cycle telemetry: [`HybridEngine.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/HybridEngine.swift) (`setAneShExpEnabled`, `Q4H_ADAPTIVE_SHEXP=proactive|reactive|duty|off`)
- Chip defaults (`defaultGpuDecodeShared = (family == .a20) ? false : true`): [`HardwareProfile.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/HardwareProfile.swift)
- `/health` live per-stage `ms_per_cycle`, `ane_shexp`, `adaptive_shexp`, `shexp_switches`: [`OpenAIServer.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/OpenAIServer.swift)
- Dynamic runtime ShExp hook (`q4h_m4_hybrid_set_ane_shexp`): [`q4_metal4_full.inc.mm`](../research/qwen4/m6_ane/q4_metal4_full.inc.mm)
