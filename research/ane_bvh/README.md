# Swift native BVH on Core AI

This ANEMLL Forge experiment tests whether a fixed level-parallel BVH broad phase can run usefully on the M6 Neural Engine. It does not assume that Metal kernels can execute on the ANE.

## Native versus Python responsibilities

- **Swift:** deterministic triangle scene, balanced CPU BVH construction/reordering, CoreAI model loading, input packing, an independent scalar oracle, four-ray `SIMD4<Float>` NEON brute-force and BVH traversal paths, inference, parity checks and timings.
- **Python:** offline Core AI Torch export only. Forge's public authoring path currently supplies `coreai_torch.TorchConverter`; runtime execution does not import Python, NumPy or PyTorch. Use the pinned conversion requirements on Python 3.13: `coreai-opt 0.2.1` declares Python `<3.14`, Torch `<=2.11`. A Python 3.15.3 / Torch 2.15.0 export was accepted, but produced an ANE compile failure and GPU fallback in the first prototype; treat that combination as unsupported for this experiment. `build_graph.sh` now fails clearly if the pinned 3.13 environment is absent instead of silently falling back to 3.15.

## Graph

`LevelParallelBVH` statically unrolls a balanced binary tree. Each level tests every node AABB in parallel and propagates hit masks to children. Its default `masked` graph still evaluates every leaf triangle and masks the results afterward. The optional `leaf-conditional` graph places each ray/leaf Möller–Trumbore test inside a scalar `torch.cond`; its AABB broad phase remains level-parallel and tests inactive nodes too. Both variants use fixed shapes and accept odd depths 1, 3, 5, 7 and 9 across the Swift scene builder, exporter and graph. The deterministic scene includes an off-mesh ray every eight rays to exercise the miss path. Changing depth requires exporting another `.aimodel`.

The opt-in `--host-reduction --leaf-aabb-only` masked export tests leaf boxes directly and returns per-leaf candidate distances for Swift to reduce. It relies on the normal BVH invariant that every parent box contains all descendant leaf boxes. It cuts the depth-7 / 4-ray exported FX graph from 648 to 143 call-function nodes, but its cache-purged ANE specialization exceeded 180 seconds on the current host. Keep this path experimental until a Core AI trace records an ANE Prediction and the full correctness matrix passes; it is not the default asset format.

The recursive nested-conditional traversal prototype was removed after `coreai-torch 0.4.2` raised `RecursionError` converting a depth-3 graph. The non-nested per-ray/per-leaf condition graph converts and has recorded ANE prediction intervals at depth 3 / 4 rays. Depth-5 conditional assets exported successfully, but M6 ANE compilation failed even at 1 ray per function; the exporter warns for unverified shapes. Whether the supported conditional branch saves device work at useful scale remains a benchmark question.

## Two independent ANE-preferred workers

`dual` mode divides a ray batch into two disjoint halves. `multi:N` generalizes this to 1–16 fixed-size shards. Each concurrent CoreAI call has its own `AIModel`, `InferenceFunction`, rays and output buffers; the runner compares concurrent execution with the same calls run serially. Outputs are merged and checked against an optimized Swift scalar brute-force oracle, and the oracle time is reported separately.

The framework exposes only a preferred compute-unit kind, not an ANE index/affinity. Thus the calls are **two independent ANE-preferred jobs**, not a software guarantee that job A is pinned to ANE group 0 and job B to group 1. Use the CoreAI Instruments trace to verify whether this workload actually occupies both engines on the M6.

## Build and run

Create the pinned conversion environment once, export the graph, then compile and run the native Swift CLI:

```sh
uv python install 3.13
uv venv --python 3.13 .venv-bvh313
uv pip install --python .venv-bvh313/bin/python -r requirements-conversion.txt
cd research/ane_bvh
../../.venv-bvh313/bin/python build.py --depth 5 --rays 512
xcrun swiftc -O -swift-version 5 Runner.swift Scene.swift -framework CoreAI -o ane_bvh
./test_scene.sh
./ane_bvh artifacts/ane_bvh_d5.aimodel 5 ane 10 100 single
./ane_bvh artifacts/ane_bvh_d5.aimodel 5 ane 10 100 dual
../../.venv-bvh313/bin/python build.py --depth 3 --rays 4 --traversal leaf-conditional --out artifacts/ane_bvh_d3_leaf_cond.aimodel
./ane_bvh artifacts/ane_bvh_d3_leaf_cond.aimodel 3 ane 2 20 dual
../../.venv-bvh313/bin/python -m unittest test_model.py -v
```

The final arguments are optional: `ane_bvh <model.aimodel> <depth> [ane|gpu] [warmup=10] [repeats=100] [single|dual|multi:N] [verify=1|0]`. Build with `--rays 64` to make each independent worker process 64 rays; `multi:4` runs four disjoint 64-ray shards. By default the runner checks CoreAI and NEON outputs against an independent scalar Swift oracle, and checks NEON against that same oracle. `verify=0` is for repeated load-generator processes after a matching model has already passed parity. A preferred compute unit is not proof of actual placement. CoreAI `.cpu` specialization is not exposed as a supported baseline in this runner.

`./test_scene.sh` builds a standalone Swift parity harness without CoreAI and checks 38 scene/batch combinations against the scalar oracle, including incomplete four-ray packets, parallel rays on AABB boundaries, hit/miss cases, and randomized oblique rays. It checks both NEON brute-force and NEON BVH results.

`./test_ane_correctness.sh` runs a hardware-backed CoreAI correctness matrix on Apple Silicon. By default it exports/uses depth-3 masked graphs with 4, 8, and 16 rays per task; each shape gets vertical-hit, oblique-hit, and root-miss inputs, then single, dual, and four-worker runs against the independent Swift scalar oracle. It purges only the matching cached model specialization before each case (`PURGE_MODEL_CACHE=0` disables that behavior), because a stale specialization caused `loadFunction("main")` to fail until its model-specific cache entry was deleted. Override `DEPTH`, `RAYS_LIST` (or `RAYS` for one shape), `PATTERNS`, `TRAVERSAL`, `MODEL`, and `REPEATS` to probe another fixed-shape asset. A CoreAI model load or inference/compilation failure is a failed case, never counted as correctness coverage; the script continues through the matrix to report all cases. Use Core AI Instruments to verify hardware placement; a preferred `.neuralEngine` request by itself does not prove ANE execution.

## What the timings mean

Reported CoreAI call time includes the async invocation and runtime output allocation. It excludes model loading and Swift scene construction/input packing. With parity enabled, the runner reports seven-sample median times for the scalar CPU oracle, four-ray NEON brute-force pass, and four-ray NEON BVH traversal; each timing includes a warm-up call. Python is not in the inference path. For an end-to-end performance claim, separately time Swift BVH construction, tensor packing, CoreAI calls, and full-scene work.

## Current limits

- Fixed balanced topology and ray count per exported model. Dual mode launches two model calls with that fixed batch size apiece.
- Level-wide AABB work instead of dynamic per-ray traversal. The default graph evaluates every triangle; `leaf-conditional` gates each triangle test, but adds substantial control-flow overhead in the small tested graph (15.50 ms versus 0.41 ms per serial pair for matched depth-3 runs).
- The NEON BVH path vectorizes four rays' AABB tests, skips subtrees missed by every lane, then vectorizes leaf triangle tests. On the measured depth-9 / 4,096-ray scene it was about 12.4x faster than the scalar brute-force oracle and 5.5x faster than the NEON brute-force pass. On the smaller depth-5 / 512-ray scene, AABB traversal overhead made it slower than NEON brute force (0.0303 ms versus 0.0194 ms), though still faster than scalar (0.0442 ms). These are synthetic reference timings, not end-to-end renderer results or GPU/ANE replacement claims.
- Two and up to eight independent ANE-preferred calls have run concurrently and recorded ANE execution, but per-group assignment and an end-to-end win over GPU/ANE have not been demonstrated.
- This is a traversal experiment, not a renderer; it omits shading, material lookup and presentation.

Current M6 observations and limitations are recorded in [dual_ane_results_2026-12-15.md](dual_ane_results_2026-12-15.md). With model-specific cache purge enabled, depth-3 passes 27 parity cases (4/8/16 rays × three patterns × three dispatch modes), and depth-5 / 512 rays passes nine. Instruments recorded ANE Prediction for depth-3 / 4-ray, depth-5 / 512-ray, and depth-9 / 4-ray masked single runs; depth-5 / 4/64-ray traces had compile/load but no prediction. Depth-9 / 4-ray needed about a minute to specialize, while depth-9 / 512-ray and multi:4 / 4-ray exceeded 120 seconds. Depth-7 remained in specialization/load past 120 seconds. Both deeper graphs passed GPU parity at 4 rays. The traces do not identify which physical ANE group runs a prediction.

For a GPU-pressure run, export a deeper GPU model and run separate GPU and ANE assets:

```sh
../../.venv-bvh313/bin/python build.py --depth 7 --rays 512 --out artifacts/gpu_d7.aimodel
../../.venv-bvh313/bin/python build.py --depth 5 --rays 512 --out artifacts/ane_d5.aimodel
GPU_WORKERS=12 GPU_REPEATS=3000 ANE_REPEATS=100 ./bench_dual_under_gpu.sh artifacts/gpu_d7.aimodel 7 artifacts/ane_d5.aimodel 5
```

This creates sustained GPU-preferred CoreAI work while measuring the dual ANE-preferred path. First run each model once with parity enabled; the load workers skip repeated scalar-reference work to keep CPU time focused on dispatch. In the 12-worker M6 run, Instruments reported 23.5% GPU active time across the full trace window, so this workload did not saturate the GPU. Use Instruments to measure activity for each run rather than treating worker count as proof of saturation.

Next, investigate the current CoreAI `loadFunction("main")` failure, then sweep depths 3–7 and per-worker ray batches 16–256+. Record actual placement, parity, serial-versus-concurrent throughput, Swift BVH build time, packing time and end-to-end throughput. To claim independent execution on both groups, obtain evidence that distinguishes the groups; CoreAI's public API currently exposes only `.neuralEngine` as a preferred kind, with no per-group selector. Compare with brute-force triangle intersection and Metal hardware ray tracing where available.
