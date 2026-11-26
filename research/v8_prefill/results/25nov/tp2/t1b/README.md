# Gate T1b: Wired Memory Footprint, Bonded-Only Plist Probe, and Core AI Zero-Copy RDMA (`m6b`)

Measured on `m6b` (Apple M6, 24 GiB RAM, macOS 27.3 `26C5047e`) with `dual_replica` stopped under official `$S/lock.sh acquire m6b-ane neon` and `$S/replica.sh stop neon`, `swap_watchdog.sh` armed, and `jrnl.py` logging.

## Exact Commands

```zsh
zsh /Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-tp2/research/v8_prefill/pipe/tp2/run_t1b_m6b.sh
```

Raw log: [`t1b_run.log`](./t1b_run.log)

## Key Findings

### 1. Core AI Zero-Copy RDMA (`cai_buffer_address`) -> PASS

```text
COREAI_RDMA dev=rdma_en2 ptr=0x102d0c000 size=81920 -> OK (errno=0 ok)
```

`ibv_reg_mr` directly registers Core AI's `cai_buffer_address` (`libcoreai_bridge.dylib`) on `rdma_en2` with zero copies. Combined with T1's finding that Core AI mode 2 (`MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`, single-flavor bonded-only `1.0x` HWX) runs a `50.7 MiB` VQ3 half-FFN at `498.2 us` vs private direct bonded `496.5 us` (within `2 us`), **Core AI mode 2 is the clear runtime for Arch 3A ANE half-FFNs**.

### 2. Private `_ANEInMemoryModel` Default Compile Wires `2.1x` RAM on macOS 27.3

Measured on `mlp_full4_omul_T8.mlmodelc` (`383 MiB` VQ3 weights, 4 full MLPs, fresh process per mode, `iters=200`):

| Mode | Compile (ms) | Load (ms) | Median Eval (us) | Wired Delta on Load (MiB) | Factor vs 383 MiB |
|---|---:|---:|---:|---:|---:|
| `nonbonded` (`kANEFDisableBondedNetworksKey=@YES`) | 3900 | 5 | 3826.7 | **+389.7** (`2108 -> 2498`) | **1.02x** |
| `default` (bonded + nonbonded) | 7290 | 55 | 2666.8 | **+811.1** (`2062 -> 2873`) | **2.12x** |
| `plist_file` (`compiler_options.plist`) | 7403 | 51 | 2667.8 | **+808.6** (evicted `-810.1`, reloaded to `2872`) | **2.11x** |
| `plist_net` (`net_options.plist`) | 7569 | 53 | 2668.8 | **+811.1** (evicted `-813.0`, reloaded to `2870`) | **2.12x** |
| `plist_desc` (`optionsPlist:` on descriptor) | 7550 | 48 | 2735.6 | **+811.1** (evicted `-798.5`, reloaded to `2875`) | **2.12x** |
| `plist_both` (descriptor + `compiler_options.plist`) | 7570 | 54 | 2673.8 | **+811.0** (`2050 -> 2861`) | **2.12x** |

Notes:
- Apple did not fix dual-variant memory wiring in macOS 27.3 (`26C5047e`): private `_ANEInMemoryModel` default compile both compiles and wires both bonded and non-bonded variants into kernel wired memory (`2.12x` weight footprint).
- `unloadWithQoS:` does not immediately unwire the program; `aned` retains the wired mapping until process exit or recompile eviction on the same hex identifier (`-810 MiB` on recompile).

### 3. Single-Flavor Bonded-Only Plist Probe on `_ANEInMemoryModel`

None of the tested `_ANEInMemoryModel` option forms (`copt_direct`, `plist_desc`, `plist_file`, `plist_net`, `plist_both`, `plist_nested`) disabled non-bonded generation:
- On `mlp_tp0` (`50.7 MiB`, `iters=500`), all plist variants took `981-1020 ms` compile (vs `514 ms` `nonbonded`), matched `default` eval latency (`533-548 us`, `p10 483-496 us`), and wired `~2x` memory.
- Framework symbol check: `kANEFDisableBondedNetworksKey`, `kANEFCompilerOptionsFilenameKey`, and `kANEFSkipPreparePhaseKey` exist; `kANEFEnableNonbondedNetworksKey`, `kANEFModelLoadOptionKey`, and `kANEFMemoryMapToURLKey` are `(null)`.

## Decision

Use **Core AI (`MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`)** for Arch 3A ANE half-FFNs:
- `1.0x` single-flavor bonded-only HWX and wired footprint (`~3.1 GiB` per Mac for 64 VQ3 half-FFNs vs `~6.3 GiB` under dual-flavor private MIL).
- `498 us` on `50.7 MiB` `T=8` VQ3 half-FFN (matches private bonded `496.5 us`, 15% faster than non-bonded `575.8 us`).
- Zero-copy `ibv_reg_mr` directly on `cai_buffer_address` (`rdma_en2`, `OK`).
- Multi-shape weight sharing (`T=8`, `T=16`, prefill) built in.

Next step: build and benchmark the **4-layer real-weight Arch 3A prototype** (`T=8` sharded Metal GDN/Attention + Core AI mode 2 bonded VQ3 half-FFNs + zero-copy RDMA across `m6 + m6b`).

## Cleanup and Safety Verification

- `dual_replica` restarted (`replica start: ok`, `load_s: 3.1 s`, listening on `18766`).
- `m6b-ane` lock released.
- `m6b` root disk free after run: `316 GiB` (4% used).
- `m6:8765` untouched.
