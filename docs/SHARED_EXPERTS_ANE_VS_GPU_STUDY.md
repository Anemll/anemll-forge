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

### 3. Game Mode OFF + P-Core QoS vs. Game Mode ON (`head_ms` Floor Elimination & 3-Minute Throughput)

![Game Mode OFF + P-Core QoS vs Game Mode ON 3-Minute Sustained Decode](images/shexp_gamemode_on_vs_off_pcore.png)

*(Vector SVG also available: [`shexp_gamemode_on_vs_off_pcore.svg`](images/shexp_gamemode_on_vs_off_pcore.svg))*

---

## Root-Cause Diagnosis: Apple A20's Three Discrete GPU P-States

To isolate the slowdown without guesswork, we added rolling 12-cycle per-stage `ms/cycle` profiling (`cycle_ms`, `trunk_gpu_ms`, `moe_gpu_ms`, `moe_io_ms`, `head_ms`, `mtp_ms`, `ane_ms`, `gpu_wall_ms`, `slru_hit_pct`) directly to `GET /health` ([`HybridEngine.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/HybridEngine.swift), [`OpenAIServer.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/OpenAIServer.swift)).

Because `head_ms` (`248K Q5_K` LM Head matvec) is a **100% pure Metal GPU kernel** with zero CPU, ANE, or SSD I/O involvement, it serves as an exact hardware clock probe. Across repeated runs on AlexDuo, `head_ms` revealed **three discrete GPU P-states** enforced by iOS CLPC long before `ProcessInfo.thermalState` leaves `nominal`:

| Apple A20 GPU P-State | Measured `head_ms` | Relative Clock | Typical `cycle_ms` | Typical Decode Speed |
|---|---:|---:|---:|---:|
| **Peak (PL2 Burst)** | **`5.7–6.0 ms`** | `1.00×` | `72–94 ms` | **`28–49 tok/s`** |
| **Mid (Sustained Warm)** | **`7.4–8.6 ms`** | `~0.72×` | `127–164 ms` | **`18–26 tok/s`** |
| **Low-Mid (No-Game-Mode Sustained)** | **`12.3–13.1 ms`** | `~0.46×` | `265–277 ms` *(30K ctx)* | **`17–20 tok/s`** *(30K, `serious`)* |
| **Floor (CLPC Power Clamp)** | **`17.3–18.0 ms`** | **`0.32×` (`3.10×` slower)** | `222–286 ms` | **`10–15 tok/s`** |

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
    S["New Decode Turn\n(Leaky-Bucket PL2 Budget 0..15s)"] --> B["Refill +0.5s/s idle\nDrain -0.6s/s prefill\nContext taper: 15s @ 0K -> 0s @ 16K"]
    B --> C{"thermal == nominal\nAND allowedBurst >= 3.0s?"}
    C -->|"Yes (Green ANE Tile)"| G["GPU ShExp Burst\n(33–39 tok/s · 73–83 ms/cyc)"]
    C -->|"No (Red ANE Tile)"| A["40L ANE ShExp\n(Sustained / Long Context)"]
    G --> T{"elapsed >= allowedBurst\nOR (cycles >= 16 AND head_ms >= 7.8 ms)\nOR thermal != nominal?"}
    T -->|"No (Short reply finishes!)"| G
    T -->|"Yes (<1 us live switch)"| A
    A --> D["Sustained Decode\nPeak/Mid/Low-Mid GPU Clock"]
```

### Adaptive Policy & Leaky-Bucket Budget (`c3372f0` / `80ebd9e` / `aca5393`)
- **`proactive` with Leaky-Bucket PL2 Budget (Winner — Default on Apple A20 `h19p`):** Models A20 Pro's short-term GPU thermal/power budget as a `0..15s` bucket (`+0.5s` per idle second, `-0.6s` per prefill second, linearly tapered `15s @ 0K → 0s @ 16K`, zeroed whenever `thermal != nominal`, minimum `3.0s` hysteresis). Starts eligible turns on **GPU ShExp** (UI `ANE` tile **green**, Server banner `· GPU burst`), then proactively flips in `< 1 µs` to **40L ANE ShExp** (UI `ANE` tile **red**, Server banner `· ANE 40L`) when the budget drains, `thermal != nominal`, or post-warmup (`cycles >= 16`) 4-cycle `head_ms >= 7.8 ms`.
  - Verified short burst (`250`-tok C11): **100% GPU ShExp** (`sw=1`, **`33.32 tok/s`**, `head = 6.1 ms`, `ane = 14.9 ms`).
  - Verified 4-turn `pi` workflow: Turn 4 after a 10s idle pause automatically earned a `5.8s` GPU burst (**`32.9 tok/s`**, `head = 5.8 ms`, `ane = 14.3 ms`) before switching cleanly to 40L ANE.
  - Verified 90s sustained (`3,500`-tok prompt): **`39.4 tok/s`** GPU burst at `t=10s` → seamless switch at `t=15s` → **`2,391 tok` (`27.0 tok/s` avg, `32.7 tok/s` at `t=90s`)**.
- **`duty` (Rejected):** Flipping *back* from ANE → GPU at `t = 40s` immediately heated the GPU (`head_ms` jumped `5.7 → 8.4 ms`) and cost ~400 tokens vs. staying on ANE.
- **`reactive` (Rejected):** Waiting until `head_ms` already degraded starts the ANE handoff with an already-depleted PL2 bucket.
- **Zone 3 `gpu_floor` flip-back (Tested & Rejected in `80ebd9e`):** Switching back to GPU once `head_ms >= 16.5 ms` tied `ane_sustained` (`251.3 ms/cyc` vs. `242–256 ms/cyc`) while keeping the GPU hotter so CLPC could not recover out of the `17.7 ms` floor. Staying on 40L ANE once warm is strictly better.
- **3-Way UI Control (`Adaptive | ANE 40L | GPU`):** Exposed as a segmented selector in Engine Settings (`HybridDecodeSharedMode`, default `Adaptive` on A20 Pro), with live monotonic `ANE` call telemetry in both Chat Mode and Server Mode (`+6 calls/cyc` on GPU burst → `+46 calls/cyc` on 40L ANE).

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

## Follow-Up Findings: iOS Game Mode OFF, 30K Multi-Turn Sessions & P-Core ANE Promotion

Disabling per-app **iOS Game Mode** (via Control Center, required to use iPhone Mirroring while serving `pi` over LAN) revealed two major OS scheduling behaviors on Apple A20 Pro:

### 1. Live 30K-Context Multi-Turn Session (`No Game Mode + Adaptive 40L ANE`)

Over a 25+ minute live `pi` coding session on AlexDuo (`KV8`, `48K` max ctx, `pos = 29,848`, `b5d0778` before P-core QoS promotion), **No Game Mode + Adaptive 40L ANE** sustained **`17.1–17.4 tok/s` even at `thermal: serious`**:

| Metric (AlexDuo A20 Pro, `KV8`, `48K` ctx) | **No Game Mode · Prev Turn** (`pos ~28K`, `1,502 tok`, `87.7s`) | **No Game Mode · Live Turn** (`pos 29,848`, `1,755 tok`, `100.6s`) | **Single 8.6-Min Uninterrupted Turn** (`pos 10.1K`, `6,580 tok`, `518s`) | **Game Mode ON · GPU ShExp** (`pos 25.6K`, `3,471 tok`, `321s`) |
|---|---:|---:|---:|---:|
| **Decode Speed** | **`17.1 tok/s`** (`MTP5 4.74`) | **`17.4 tok/s`** (`MTP5 4.58`) | `12.7 avg / 14.8 rec` (`MTP5 3.92`) | `10.8 tok/s` |
| **`head_ms` (GPU Clock)** | **`13.1 ms`** *(Low-Mid DVFS)* | **`12.3 ms`** *(Low-Mid DVFS)* | `17.3–17.8 ms` *(Floor)* | `17.7 ms` *(Floor)* |
| **`moe_gpu_ms`** | `42.4 ms` | **`39.4 ms`** | `63.8 ms` | `~62 ms` |
| **`trunk_gpu_ms` (QSA + GDN)** | `102.7 ms` | `97.9 ms` | `94.3 ms` | — |
| **`mtp_ms`** | `31.0 ms` | `28.4 ms` | `27.4 ms` | — |
| **`ane_ms` (6L GDN + 40L Sh)** | `40.6 ms` | **`34.7 ms`** | `50.2–62.9 ms` | — |
| **`moe_io_ms` / SLRU Hit** | `49.4 ms` (`84.9%`) | `53.3 ms` (`83.4%`) | `40.1 ms` (`91.6%`) | — |
| **`cycle_ms`** | `276.7 ms` | `269.1 ms` | `264.6–273.2 ms` | `286.1 ms` |
| **Thermal State** | `serious` | **`serious`** | `fair → nominal` *(still floored!)* | `fair` |
| **Memory (`RAM` / `Avail` / `Comp`)** | `2.79 GB` / `5.80 GB` / `1,043 MB` | `2.79 GB` / `5.80 GB` / `1,043 MB` | `3.54 GB` / `5.05 GB` / `184 MB` | `4.80 GB avail` / `904 MB` |

**Key Takeaways:**
1. **Smooth intermediate DVFS (`12.3–13.1 ms`) beats hard Game-Mode boost→cliff:** With Game Mode ON, iOS boosts GPU clocks harder upfront, exhausts thermal headroom, and snaps down to the **`17.8 ms` (`0.32×`)** floor. Without Game Mode — combined with Adaptive keeping every turn past `16K` strictly on **40L ANE** (`shexp_switches = 2`, `allowed_burst_sec = 0`) — iOS CLPC settles into a **`12.3–13.1 ms` (`~0.46×`)** intermediate P-state instead of hitting the `17.8 ms` floor (`moe_gpu = 39.4 ms` vs `63.8 ms`, **`1.62×` faster MoE**), delivering **`+60%` higher speed at 30K context under `thermal: serious`** (`17.4 t/s`) than GPU ShExp at 28K under `thermal: fair` (`10.8 t/s`).
2. **Real tool-turn cadence prevents permanent floor lock-in:** On an uninterrupted **8.6-minute (`518s`, `6,580 tok`)** single turn, CLPC locked the GPU at `17.3–17.8 ms` (`12.7 t/s`) and refused to unclamp even after `thermal` cooled back to `nominal`. In contrast, realistic **`~90–100s` agent turns** separated by `~2s` tool pauses let CLPC stay in the `12.3–13.1 ms` tier across 25+ minutes up to 30K context.
3. **30K context QSA attention becomes the primary cycle term (`trunk_gpu_ms = 97.9 ms`):** At `pos = 29,848`, KV8 QSA KV uses `~333 MiB`, dynamic KV↔SLRU trimming keeps `3,471 / 4,586` active SLRU slots (`5.80 GB` avail, zero OOM pressure), SSD I/O (`53.3 ms`) overlaps cleanly behind GPU/ANE, and `trunk_gpu_ms` (`97.9 ms` out of `269 ms`) dominates.

### 2. E-Core ANE Runner Demotion Without Game Mode & P-Core QoS Promotion (`bb6e372`)

During a cold `No Game Mode` turn (`pos = 3.5K`, `allowed_burst_sec = 10.3s`, `shexp_switches = 2`), `/health` caught a striking XNU scheduler regression on `b5d0778`:

| Elapsed | Zone | `thermal` | `head_ms` | `moe_gpu_ms` | `moe_io_ms` (Hit) | **`ane_ms`** | Recent Speed |
|---:|---|---|---:|---:|---:|---:|---:|
| **`t = 20.4s`** (`699 tok`) | `ane_sustained` | `nominal` | `6.4 ms` | `19.8 ms` | `48.4 ms` (`86.2%`) | **`19.7 ms`** | **`35.3 tok/s`** |
| **`t = 38.6s`** (`1,024 tok`) | `ane_sustained` | `nominal` | `8.6 ms` | `22.3 ms` | `20.4 ms` (`94.9%`) | **`85.7 ms` (`4.3×`!)** | **`13.9 tok/s`** |

- **Root Cause:** Without Game Mode pinning foreground tasks to Performance cores, XNU CLPC demoted `AneShExpRunner`'s `.userInitiated` Swift Concurrency tasks (`QOS_CLASS_USER_INITIATED = 25`) onto **Efficiency cores** after ~30s of sustained ANE work — inflating `ane_ms` by **`+66 ms/cycle`** (`19.7 → 85.7 ms`) while `thermal` was still `nominal` and GPU/SSD were fast.
- **Fix (`bb6e372` + `00392bd`):** Enabled the dedicated `com.anemll.qwen4.ane_shexp` serial GCD queue (`qos: .userInteractive`) by default for 40L ANE decode (`Q4H_ANE_SH_QUEUE != "0"`), promoted `AneShExpRunner` completion tasks, Server HTTP inference dispatch (`OpenAIServer.swift`), and Chat decode tasks (`HybridChatView.swift`) to **`.high` (`QOS_CLASS_USER_INTERACTIVE = 33`)** P-core QoS, and disabled `LSSupportsGameMode` in iOS `Info.plist`.

### 3. Controlled 3-Minute Rerun: Game Mode ON vs. Game Mode OFF + P-Core QoS (`efefd1c`)

Using the identical `max_tokens: 6000` prompt on AlexDuo (`KV8`, `48K` ctx, `Q4H_SPIN_US=1500`; note the 10:43 No-Game-Mode run followed a 35K-context session so the chassis started warm and remained `thermal: serious` across 153s cooldowns):

| Mode (`180s` run, AlexDuo A20 Pro) | **Game Mode ON** *(07:42, cold)* | **Game Mode OFF + P-Core (`efefd1c`)** *(10:43, warm)* | Hardware Takeaway |
|---|---|---|---|
| **Adaptive (`GPU→40L ANE`)** | **`4,260 tok` (`23.9 t/s`)** · `head 5.7–17.6 ms` (`≥16.5 ms`: `3/18`) · `ane med 38.5 ms` · `nominal` | **`3,109 tok` (`17.3 t/s`)** · **`head 5.7–11.9 ms` (`≥16.5 ms`: `0/18`!)** · `ane med 42.0 ms` · `nom→serious` | **Adaptive still #1 (`+22%` vs Static ANE, `+26%` @ 80s vs Static GPU); `0/18` floor hits!** |
| **Static 40L ANE** *(warm/serious)* | `2,663 tok` (`15.0 t/s`) · `head 5.7–18.2 ms` (`≥16.5 ms`: `11/18`) · `ane med 74.4 ms` (peak `105.4 ms`) | `2,550 tok` (`14.2 t/s`, started `serious`) · **`head 5.9–12.2 ms` (`≥16.5 ms`: `0/18`!)** · `ane med 65.7 ms` (peak `87.5 ms`) | **Zero `17.8 ms` floor hits even starting at `serious`; P-core QoS cut `ane_ms` `-9 ms` med / `-18 ms` peak** |
| **Static GPU ShExp** *(warm/serious)* | `2,760 tok` (`15.5 t/s`, `@80s = 1,479`) · `head 5.7–17.9 ms` (`≥16.5 ms`: `14/18`) | `@80s = 1,160 tok` (`14.5 t/s`, started `serious`) · **`head 10.1–14.4 ms` (`≥16.5 ms`: `0/8`!)** *(unattended suspend @ 85s, 0 crashes)* | **Slowest mode (`-26%` vs Adaptive @ 80s); still `0/8` floor hits** |

**What this proves:**
1. **`LSSupportsGameMode = false` completely eliminated the `17.8 ms` (3.1×) CLPC floor across every single sample (`0 / 44` vs `28 / 54` with Game Mode ON)** — even when starting runs at `thermal: serious`, GPU clocks stayed smoothly in `8.6–12.2 ms` (`Adaptive` / `40L ANE`) instead of slamming to `17.8 ms`.
2. **P-core `.userInteractive` / `.high` QoS (`bb6e372`) eliminated the `85 ms` E-core ANE spike in Adaptive mode** (`ane_ms` median `42.0 ms`, `36.2 ms` at `t=180s`, vs `38.5 ms` with Game Mode ON).
3. **Adaptive (`GPU→40L ANE`) remains the clear winner under both Game Mode ON and Game Mode OFF** (`+54%` cold vs Static GPU; `+22%` warm vs Static 40L ANE and `+26%` @ 80s vs Static GPU).

---

## Summary Model & Architecture Recommendations

Our full 3-minute, 28K–30K long-context, and Game Mode ON/OFF studies establish the optimal policy for Apple A20 Pro (`h19p`):

1. **Zone 1 (`0–15s`, Cold Short Context, `thermal == nominal`, `pos < 16K`):** **GPU ShExp** wins (`73–83 ms/cyc`, `33–55 tok/s`) via leaky-bucket PL2 burst budgeting (`+0.5s/s` idle refill, `-0.6s/s` prefill drain, linear taper to `0s` at `16K`).
2. **Zone 2 (`Sustained >15s`, `pos >= 16K`, or `thermal != nominal`):** **40L ANE ShExp** wins decisively — staying on 40L ANE keeps GPU in Peak/Mid (`5.7–8.6 ms`, Game Mode ON) or Low-Mid (`12.3–13.1 ms`, No Game Mode @ 30K `serious`) instead of clamping to `17.8 ms` (`+54%` tokens over 3 min; `+60%` at 30K context).
3. **No Zone 3 Flip-Back:** Live testing (`80ebd9e`) confirmed switching back to GPU at `17.7 ms` ties `ane_sustained` (`251 ms/cyc` vs `242–256 ms/cyc`) while preventing GPU cooldown recovery.
4. **Always pin ANE & Decode tasks to `.high` / `.userInteractive` QoS (`bb6e372`):** Prevents XNU E-core demotion (`19.7 → 85.7 ms` `ane_ms` spikes) when running with Game Mode disabled (e.g., iPhone Mirroring + LAN Server Mode).

### Source References
- Runtime switcher, leaky-bucket budget, `HybridDecodeSharedMode`, P-core `AneShExpRunner` & rolling 12-cycle telemetry: [`HybridEngine.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/HybridEngine.swift) (`setAneShExpEnabled`, `beginAdaptiveShExpTurn`, `stepAdaptiveShExpTurn`, `Q4H_ADAPTIVE_SHEXP`, `Q4H_ANE_SH_QUEUE`)
- Chip defaults (`defaultGpuDecodeShared = (family == .a20) ? false : true`): [`HardwareProfile.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/HardwareProfile.swift)
- `/health` live per-stage `ms_per_cycle`, `ane_shexp`, `adaptive_shexp`, `shexp_zone`, `gpu_budget_sec`, `shexp_switches`, live Server `ANE` telemetry & `.high` dispatch QoS: [`OpenAIServer.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/OpenAIServer.swift)
- 3-way segmented `Decode Shared Experts` UI (`Adaptive | ANE 40L | GPU`) & green/red `ANE` tile indicator: [`HybridChatView.swift`](../research/qwen4/ios_qwen4_verify/AnemllForge/HybridChatView.swift)
- Dynamic runtime ShExp hook (`q4h_m4_hybrid_set_ane_shexp`): [`q4_metal4_full.inc.mm`](../research/qwen4/m6_ane/q4_metal4_full.inc.mm)
