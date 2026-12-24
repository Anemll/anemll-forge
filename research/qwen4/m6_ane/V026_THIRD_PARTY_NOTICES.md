# Third-party notices for the v0.2.6 benchmark candidates

These notices cover code in this folder that is off by default. The rest of the repository keeps its own licence and notices.

## Context copy: `v026_context_copy.inc.mm`

A C++ version of a rule that passed through three projects. Names, constants and the short-match extension follow the Swift version.

| Source | File | Licence |
|---|---|---|
| [mlxfast-qwen4-35b-a3b-engine](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine), read at `d81696c17187e632e53166d27ad1754145d198bb` | `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen4Exp/Qwen4ExpMTPContextCopy.swift`, "Copyright (c) 2026 Eigen Labs / Darkbloom" | MIT |
| [oMLX](https://github.com/jundot/omlx) | `omlx/patches/mlx_lm_mtp/context_copy.py`, "SPDX-License-Identifier: Apache-2.0" | Apache-2.0, full text in [`V026_LICENSE_APACHE_2.0_oMLX.txt`](V026_LICENSE_APACHE_2.0_oMLX.txt) |
| [TensorFold](https://github.com/ashhart/TensorFold) | `SuffixLookupProposer`, which oMLX names as MIT | MIT |

Changes made here: rewritten in C++ for this engine, token history synchronised from the engine, a limit on stored positions, copies kept to the engine's normal verify width, and new statistics. The Swift version's wide copies and re-alignment after a break are not included.

From oMLX's NOTICE file:

> oMLX
> Copyright 2025 oMLX contributors

The rest of that NOTICE covers FITQ code, which is not used here.

## Shorter last layer: `v026_layer39_trim.inc.mm`

The idea of running the last layer's query, experts and head on only the final prompt rows, while storing keys and values for every row, was studied in `Qwen4ExpPromptLastRow.swift` ("Copyright (c) 2026 Eigen Labs") from the same mlxfast repository, under the MIT licence below. The code here is written for this engine's own buffers and kernels. It keeps about 256 rows instead of 64.

## Prefill kernels: `gdn_norm_gate_fast_kernel` and `router_pf_nax_fused_exact_t`

These follow the arithmetic of this engine's existing kernels. The same mlxfast repository was consulted while they were written, and it also has a combined norm-and-gate kernel and a combined softmax-and-top-8 kernel.

## Licence texts

### mlxfast-qwen4-35b-a3b-engine

```text
MIT License

Copyright (c) 2026 Layr Labs, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

This license covers the mlxfast challenge harness, benchmark pipeline, model
runtime, transform, tests, and documentation in this repository. Model
weights are NOT distributed in this repository; the Qwen 4 35B-A3B model
(`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, Apache-2.0) that this harness downloads
and benchmarks is a third-party work — see THIRD_PARTY_NOTICES.md for its
license and attribution.
```

### mlx-swift-lm, the folder that holds the Swift files

```text
MIT License

Copyright (c) 2024 ml-explore

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### TensorFold, code written before 0.6.0

```text
MIT License

Copyright (c) 2026 TensorFold contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
