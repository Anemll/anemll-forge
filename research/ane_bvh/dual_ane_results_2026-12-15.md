# Dual ANE BVH experiment — 2026-12-15

## Setup

- Host: M6 Mac mini, macOS 27.2.1, Xcode 27.3 / Swift 6.4.4.
- Export: Forge's pinned conversion requirements in Python 3.13.18; Torch 2.11.0; CoreAI Torch 0.4.2.
- Graph: depth 5, 32 leaves / triangles; fixed batch of 512 rays per worker.
- Runtime: Swift CoreAI API, two separately loaded `AIModel` instances, ANE-preferred specialization, independent ray shards and output buffers.
- Correctness: both shards pass the scalar Swift oracle (hit mask and nearest distance, tolerance 0.02).

## Measurements

| Run | Total rays | Median pair time | Result |
| --- | ---: | ---: | --- |
| Two workers, serial | 1,024 | 0.6461 ms | parity passed |
| Two workers, concurrent | 1,024 | 0.6112 ms | parity passed; 1.057x over serial |
| One worker | 512 | 0.3272 ms | parity passed |

The Core AI Instruments trace recorded ANE compile/load/prediction activity. Its aggregate ANE channel does not identify which 16-core group handled a request, and the measured concurrent gain is small. Therefore this verifies ANE execution and concurrent independent BVH requests, but **does not verify one request per physical ANE group**.

## GPU pressure run

- GPU workload: 12 independent GPU-preferred worker processes, each running a depth-7 / 128-leaf graph with 4,096 rays for 1,000 calls (the model passed parity separately before the load run).
- ANE workload: two independent depth-5 / 32-leaf model instances, each processing 512 disjoint rays per call; outputs passed parity.
- ANE pair timing under GPU pressure: serial 0.6681 ms, concurrent 0.6202 ms (1.077x).
- Core AI Instruments 8.727-second capture: 5,991 GPU Compute intervals from the 12 workers, with a global active-time union of 2.048 seconds (23.5% of the trace window); 410 Neural Engine Prediction intervals; about 3.527 ms of recorded ANE/GPU interval overlap.

This confirms ANE predictions occurred during a GPU compute workload and remained correct. The synthetic workload reached only about 23.5% GPU active time across the captured window, so it did **not** saturate the GPU. The public trace still aggregates both ANE groups and cannot prove physical group assignment.

## Exporter control

An earlier export using Python 3.15.3 / Torch 2.15.0 produced an ANE compiler failure and a Core AI trace with zero ANE hardware intervals. The same graph exported using the pinned Python 3.13.18 / Torch 2.11.0 / CoreAI Torch 0.4.2 environment produced ANE activity. Keep Python out of runtime; use only the supported converter environment for `.aimodel` generation.

## Current Core AI graph limitation

The default Core AI graph computes every leaf triangle intersection and then masks results with BVH traversal. The optional `leaf-conditional` graph gates the triangle test per ray/leaf, but its measured latency is much worse. Neither Core AI graph path has shown a BVH speedup over a comparable brute-force baseline. The separately measured native Swift NEON CPU BVH results are reported below.

## Depth-range fix

The graph constructor previously rejected depth 9 even though the Swift scene builder and exporter accepted it. The graph now accepts the same odd depths (1, 3, 5, 7, 9); two unit tests cover the supported and rejected depths. A depth-9 / 512-leaf / 4-ray asset exported with the pinned environment and ran in dual ANE-preferred mode on M6; both shards passed the Swift scalar oracle, including the deterministic miss ray. Serial/concurrent pair medians were 0.4260/0.4287 ms (0.994x). This confirms the depth-9 shape executes, not a speedup or separate physical ANE-group assignment.

## Conditional traversal experiment

A recursive per-ray BVH graph with nested conditions failed conversion at depth 3 with `RecursionError` inside `coreai_torch`'s nested `replace_cond` handler and was removed. A simpler non-nested `leaf-conditional` variant keeps the level-parallel AABB pass, then wraps each ray/leaf triangle test in its own scalar `torch.cond`.

- Depth 3, 4 rays per task; 8 leaves; dual mode; both outputs passed the Swift scalar oracle.
- Core AI Instruments recorded 131 `Neural Engine Prediction` intervals (Apple Neural Engine channel) in a 1.661-second capture.
- Matched depth-3 comparison, same 4 rays per task, dual mode, deterministic miss included, 2 warmups and 20 repeats: masked serial pair median 0.4062 ms; leaf-conditional serial pair median 15.4964 ms (38.1x slower). The conditional run's concurrent pair median was 13.3394 ms (1.162x over its own serial pair).

This establishes that the non-nested conditional graph converts, runs with ANE activity, and preserves both hit and miss results. Its latency is about 38.1x the matched masked graph; conditional-control overhead dominates this configuration. Instruments does not report skipped triangle FLOPs, and this is not evidence of a BVH speedup or dual physical-group assignment. The conditional path remains an opt-in experiment; the masked graph remains the default. Larger batched configurations need benchmarking before choosing this path.

Depth-5 conditional assets exported at both 4 rays and 1 ray per task, but both produced `_ANECompiler: ANECCompile() FAILED` on M6. Swift parity output after the compile error does not count as ANE success because Core AI may use another compute unit. A branch that returns a batch of intersections also failed ANE compilation at depth 3, and a grouped two-triangle branch failed similarly. Those unverified variants were removed; `build.py` warns unless the conditional shape is the recorded depth-3 / 4-ray configuration.

## Multi-worker scheduling sweep

The Swift runner now accepts `multi:N` (1–16 independent model/function instances, each with disjoint rays and output buffers) and reports the time for a Swift brute-force oracle separately. A depth-9, 4-ray-per-worker masked model passed parity for all worker counts. With 100 repeats, concurrent batch speedups over serial dispatch were 1.029x (2 workers), 1.086x (4), and 1.091x (8); batch medians were 0.3794, 0.7414, and 1.3578 ms, respectively. These short calls show modest gains, not stable physical-engine scaling.

An 8-worker Core AI trace recorded 1,869 aggregate `Neural Engine Prediction` intervals, but the maximum overlap between those intervals was 1. The trace cannot label physical ANE groups; for this graph and batch size it provides no evidence of simultaneous execution on both groups. Larger per-task workloads remain necessary to see whether meaningful parallel scheduling occurs.

## Larger GPU / ANE workload

A depth-9 masked graph with 4,096 rays per inference (2,097,152 ray/triangle candidate pairs) passed the Swift oracle on both GPU and ANE-preferred runs with stable interior-hit rays. GPU median call time was 7.5098 ms (p10 6.9442, p90 7.8335); ANE-preferred median was 13.1583 ms (p10 13.0515, p90 13.3795). The native Swift brute-force oracle took 5.4725 ms for the GPU run and 5.7239 ms for the ANE run. Thus this graph was slower than both measured alternatives on this workload; the result demonstrates execution and parity, not acceleration. A separate Core AI Instruments capture recorded seven ANE prediction intervals in a 0.825-second window.

With 4,096 rays per task, concurrent scheduling did not improve aggregate latency: for 2, 4 and 8 independent workers, measured concurrent/serial speed ratios were 0.998x, 0.996x and 0.996x. All worker outputs passed the Swift oracle. A `multi:2` Core AI trace recorded 122 ANE prediction intervals with maximum interval overlap 1. These observations do not show two-group placement or useful parallel scaling.

A second attempt used 8,192 GPU rays per inference under twelve GPU-preferred workers. A separate GPU run passed parity at 14.6735 ms median against a 10.9962 ms Swift brute-force reference. The subsequent Instruments-wrapped pressure capture terminated with exit 133 before a usable GPU/ANE interval set was recorded. A direct rerun also failed at `loadFunction("main")` with `Foundation._GenericObjCError.nilError` (the model advertised `main`); therefore that attempt supplies no GPU saturation or concurrent ANE result. The failure is recorded as an unresolved Core AI runtime/load condition, not a model parity result.

Follow-up isolation: a fresh depth-5 / 512-ray asset exported with the pinned converter still ran on the GPU and passed parity (1.1425 ms in a one-repeat smoke run), while ANE specialization failed at `loadFunction("main")` with the same generic error. The depth-3 / 4-ray ANE asset still passed parity (0.6750 ms in a one-repeat smoke run), narrowing the present failure to larger tested ANE graph shapes rather than all Core AI execution. The older depth-9 measurements remain valid historical observations, but this follow-up could not reproduce their ANE load. The runner also now makes one untimed inference when `warmup=0`, so oracle validation never reads untouched output buffers.

After the runner changes, depth-3 / 4-ray `multi:2` ANE smoke runs passed parity. Four low-repeat runs measured 2.054x (five repeats), 1.832x (three), 1.747x (three) and 1.753x (five) concurrent-batch speedup over serial. They confirm the generalized task-group path executes but are not stable scaling estimates and do not identify physical ANE groups.

## Swift NEON CPU BVH traversal

`referenceNEONBVH` processes four rays per packet, tests each level-ordered node AABB across the packet, prunes a subtree when every lane misses, and vectorizes Möller–Trumbore tests at active leaves. Child indices follow the scene builder's breadth-first layout (left-child group then right-child group). `referenceNEONBruteForce` uses the same packet triangle math without AABB pruning. `referenceScalar` remains an independent oracle. The runner compares both NEON implementations and CoreAI against scalar, then reports seven-sample medians after one warm-up call.

On the M6 / Swift 6.4.4 host, depth 9 with 4,096 rays and 512 triangles passed NEON brute-force, NEON BVH and GPU parity (`max_abs_t=0`). Across four runs of the optimized implementation, scalar medians were 5.4187–5.4418 ms, NEON brute-force 2.4057–2.4168 ms, and NEON BVH 0.4316–0.4471 ms. Thus this fixed, spatially coherent synthetic ray set measured about 12.4x over scalar and 5.5x over NEON brute force. `otool` inspection confirmed four-lane NEON instructions in the optimized code. On depth 5 with 512 rays and 32 triangles, smoke runs measured 0.0442–0.0444 ms scalar, 0.0194 ms NEON brute-force, and 0.0303–0.0306 ms NEON BVH; tree traversal overhead outweighed pruning at this smaller graph shape.

The standalone `test_scene.sh` harness passes 38 parity cases across depths 1, 3, 5 and 9; ray batches include every tail size from one to three lanes, parallel rays on AABB boundaries, deterministic hits and misses, and 257 deterministic randomized oblique rays. Both NEON paths are checked against the scalar oracle. The Python exporter shape suite passes both tests. Integration smoke runs passed depth-9 GPU parity and depth-3 `multi:2` ANE parity.

## Core AI correctness matrix

Added `test_ane_correctness.sh` to exercise fixed-shape Core AI assets against `referenceScalar` in single, dual and four-worker modes. `ANE_BVH_RAY_PATTERN` selects deterministic runtime inputs without changing the exported graph: vertical hits, oblique hits with periodic root misses, and all-root-miss rays. The suite exports depth-3 masked assets for 4, 8 and 16 rays per task. It purges only the matching CoreAI model specialization before each case by default; set `PURGE_MODEL_CACHE=0` to disable this.

The first run reported `Foundation._GenericObjCError.nilError` loading depth-3 / 4-ray masked `main` and logged `[MPSGraph_Init] Error, could not load model for cacheIdentifier`. Deleting that asset's ANE specialization with the public `AIModelCache.default.deleteEntry(for:options:)` API restored it immediately. The depth-3 masked matrix then passed all 27 combinations (three ray batches × three input patterns × single/dual/multi:4), and a separate depth-3 / 4-ray `leaf-conditional` matrix passed all nine pattern/scheduling combinations. All runner-reported hit masks matched and hit distances were within 0.02 of the Swift scalar oracle.

Core AI Instruments captured the depth-3 / 4-ray masked oblique single-run with cache purge enabled. The process exited 0, parity passed, and the ANE hardware table recorded `Neural Engine Compile`, model load and one `Neural Engine Prediction` interval. A separate `leaf-conditional` `multi:4` oblique trace also exited 0 and recorded an ANE Prediction interval. This proves ANE execution for those traced configurations; the trace does not identify which physical ANE group ran the prediction or establish simultaneous use of both groups.

## Depth-5 and larger ANE sweep

The earlier depth-5 load failures did not reproduce after purging the model-specific specialization. At depth 5 / 4 rays and 64 rays, ANE-preferred inference passed scalar parity, but Core AI Instruments showed only ANE compile/load and no prediction interval. At depth 5 / 512 rays, an oblique single-worker run passed parity (`max_abs_t=0`) and its Instruments trace recorded an ANE Prediction interval. The 512-ray shape then passed all nine combinations of vertical, oblique and root-miss input patterns with single, dual and `multi:4` dispatch (512 rays per task; up to 2,048 total rays). Those additional matrix cases requested ANE and passed CoreAI parity, but were not individually traced.

Depth 7 assets exported successfully at 1, 4 and 512 rays per task. ANE-preferred depth 7 / 1 and / 4 calls timed out at 30 seconds; a later depth-7 / 4 call still timed out at 120 seconds, and /512 remained idle in specialization/load after about 60 seconds before being stopped. A 20-second Core AI trace of depth-7 / 1 showed only delegate segmentation, with no ANE hardware interval, function load or inference. The same depth-7 / 4 asset passed GPU parity.

Depth 9 / 4 rays exported and passed GPU parity. Its cache-purged ANE-preferred oblique single run completed after roughly one minute and passed scalar parity (`max_abs_t=0`); a longer Core AI trace recorded a `Neural Engine Prediction` interval. Retrying without deleting the matching model specialization failed quickly at `loadFunction("main")`, so cache purge is required for repeatability on this host. Depth-9 `multi:4` / 4 rays and single / 512 rays each exceeded a 120-second timeout. The previous depth-9 / 4,096-ray ANE result remains a historical observation and was not reproduced here. The largest-depth confirmed result is therefore single-worker depth-9 / 4-ray ANE execution; scaling its ray batch or worker count remains unresolved.

A graph-size optimization experiment replaced the masked path's serial nearest-distance minimum chain with a balanced pairwise reduction. The new depth-7 / 4-ray and depth-9 / 4-ray assets exported and passed GPU parity, but their cache-purged ANE-preferred runs both exceeded 120 seconds; the original depth-9 / 4-ray graph had completed in about one minute. The change was reverted because it did not improve specialization and regressed the reproducible depth-9 result. Core AI traces of the original depth-7 graph showed the stall during delegate segmentation, before ANE hardware activity; the original depth-9 trace progressed into delegate compilation and then completed in the longer run. This points to distinct graph/compiler behavior by depth rather than a proven single bottleneck.

### Depth-7 graph reduction follow-up

To remove work without changing the per-leaf intersection candidates, an opt-in `--host-reduction --leaf-aabb-only` export now tests the actual leaf boxes directly and returns one masked candidate distance per leaf; Swift takes the minimum and derives the hit flag. This is equivalent for a valid BVH whose parent boxes contain their descendants. The depth-7 / 4-ray FX graph fell from 648 to 143 call-function nodes (about 78% fewer); the exported asset occupied 36 KiB versus 128 KiB for the existing default asset. The new unit case uses distinct leaf triangles and boxes, checks first/middle/last leaf hits and a root miss at depths 1, 3, 5, 7 and 9, and compares reduced candidates with the original level-masked output. Python unit tests and the 38-case NEON/scalar suite pass. Default depth-7 and optimized depth-7 GPU runs passed oblique, vertical and root-miss parity with `max_abs_t=0`.

This smaller graph did **not** yet demonstrate successful depth-7 ANE specialization: its cache-purged / 4-ray ANE-preferred run remained pending beyond 180 seconds, with no prediction or parity output. Unified logs show ANE validation completing and later requests coalescing onto an in-flight `ANECompilerService` compile. At inspection the service process had run for about 18 hours and used about 99% CPU; terminating it was denied by macOS permissions. Core AI Instruments could not capture a replacement trace because `xctrace` failed to connect to `DTServiceHub`. Thus neither ANE prediction nor an ANE no-regression claim is established for this variant. The flags remain opt-in; the default graph and output contract are unchanged.
