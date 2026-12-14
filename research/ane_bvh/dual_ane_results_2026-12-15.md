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

## Current graph limitation

The default graph computes every leaf triangle intersection and then masks results with BVH traversal. The optional `leaf-conditional` graph gates the triangle test per ray/leaf, but its measured latency is much worse. Neither path has shown a BVH speedup over a comparable brute-force baseline.

## Depth-range fix

The graph constructor previously rejected depth 9 even though the Swift scene builder and exporter accepted it. The graph now accepts the same odd depths (1, 3, 5, 7, 9); two unit tests cover the supported and rejected depths. A depth-9 / 512-leaf / 4-ray asset exported with the pinned environment and ran in dual ANE-preferred mode on M6; both shards passed the Swift scalar oracle, including the deterministic miss ray. Serial/concurrent pair medians were 0.4260/0.4287 ms (0.994x). This confirms the depth-9 shape executes, not a speedup or separate physical ANE-group assignment.

## Conditional traversal experiment

A recursive per-ray BVH graph with nested conditions failed conversion at depth 3 with `RecursionError` inside `coreai_torch`'s nested `replace_cond` handler and was removed. A simpler non-nested `leaf-conditional` variant keeps the level-parallel AABB pass, then wraps each ray/leaf triangle test in its own scalar `torch.cond`.

- Depth 3, 4 rays per task; 8 leaves; dual mode; both outputs passed the Swift scalar oracle.
- Core AI Instruments recorded 131 `Neural Engine Prediction` intervals (Apple Neural Engine channel) in a 1.661-second capture.
- Matched depth-3 comparison, same 4 rays per task, dual mode, deterministic miss included, 2 warmups and 20 repeats: masked serial pair median 0.4062 ms; leaf-conditional serial pair median 15.4964 ms (38.1x slower). The conditional run's concurrent pair median was 13.3394 ms (1.162x over its own serial pair).

This establishes that the non-nested conditional graph converts, runs with ANE activity, and preserves both hit and miss results. Its latency is about 38.1x the matched masked graph; conditional-control overhead dominates this configuration. Instruments does not report skipped triangle FLOPs, and this is not evidence of a BVH speedup or dual physical-group assignment. The conditional path remains an opt-in experiment; the masked graph remains the default. Larger batched configurations need benchmarking before choosing this path.
