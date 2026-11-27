# Job B result: DFlash2 drafter re-distilled on the super-adapter model (24 Nov 2026)

Run `forge-sa32-b-20261125T012642Z` on a Colab G4 (RTX PRO 6000 Blackwell, 97,887 MiB), driven by Codex on the M4P.
Sources: `metrics.json`, `training-validation.json`, `STATUS.json` and `logs/` in
`My Drive/anemll-forge/super_adapter_drafter/forge-sa32-b-20261125T012642Z/`. Request: `colab_request_2_jobB.md`.

## Verdict

**Pass** (`metrics.json` `pass: true`). The trained LUT4 GPTQ drafter beats the init drafter, LUT4 GPTQ, on the same
held-out features: 3.449 vs 2.625 mean accepted drafts per 8-row block, **+31.4 %**.

## Final held-out comparison

Exact replay (`dflash2_target_ref.replay`, selector greedy, against the traces' actual next tokens) on the same
held-out text for every arm. The block count differs per arm because a higher acceptance covers the same text in fewer
blocks. This final score used only about 470-540 blocks (shortened to fit the G4 time), so its error bars are wider
than the validation curve below.

| Drafter | Blocks | Mean accepted (of 7) | Emitted per block | Draft acceptance | Row 1 top-1 / top-8 | Row 7 top-1 / top-8 |
|---|---|---|---|---|---|---|
| init BF16 (r2, Bonsai-trained) | 538 | 2.677 | 3.677 | 38.2 % | 69.9 / 90.5 % | 27.5 / 52.0 % |
| init LUT4 GPTQ | 541 | 2.625 | 3.625 | 37.5 % | 68.9 / 90.2 % | 28.3 / 51.8 % |
| trained BF16 | 470 | 3.530 (+31.9 %) | 4.530 | 50.4 % | 80.4 / 96.6 % | 37.7 / 58.1 % |
| **trained LUT4 GPTQ** | 472 | **3.449 (+31.4 %)** | **4.449 (+22.7 %)** | 49.3 % | 78.2 / 96.8 % | 36.4 / 58.1 % |

- LUT4 GPTQ costs 2.3 % of accepted length on the trained drafter and 1.9 % on the init drafter.
- Distribution of accepted drafts (0..7), trained LUT4: 103, 63, 53, 40, 27, 25, 21, 140; init LUT4: 168, 95, 57, 37,
  35, 34, 15, 100.

## Training

- One epoch from `--init` at LR 2e-5 (picked by the 300-update pilot: 5e-6 3.331, 2e-5 3.371, 5e-5 3.364, init
  2.949), 1,381 updates, the upstream optimizer and loss (see the request).
- Corpus: 229 SWE-smith + 30 forge bench sessions (scale800 excluded). Held-out features 30.3 GB (208 windows),
  calibration 3.9 GB (24 windows).
- Validation curve, BF16, on the fixed 4,904-block validation subset used for the pilot and for checkpoint selection:

  | Step | 0 | 256 | 512 | 768 | 1024 | 1280 | 1381 |
  |---|---|---|---|---|---|---|---|
  | Mean accepted | 2.949 | 3.379 | 3.414 | 3.417 | 3.423 | 3.424 | 3.439 |

  Most of the gain arrives in the first 256 updates; the rest of the epoch adds about 1.8 %. A second epoch was not run.

## Cost

- This run: 31.01 CU (estimate from `STATUS.json`), wall 9,966 s, G4 released and verified.
- Two failed attempts before it: about 0.91 CU (001514Z) and 1.04 CU (004027Z). Job B total about 33 of its 40 CU.

## Outputs

| File | Bytes | SHA-256 |
|---|---|---|
| `drafter_bf16/model.safetensors` | 3,848,817,896 | `7dc4d9ee2e02a5d0d27a76f4c366ba3b21d74b001619beff80d4443ebcc3da49` |
| `drafter_bf16/config.json` | 1,239 | `99775a3feac951a44abf8bdef0d4ceaf38e36a26508e1485d1875aa3f0ca3e26` |
| `drafter_lut4_gptq/drafter_quant.safetensors` | 1,796,249,024 | `5bf0bf443c25ba0762637572fd31eeb06ffc5539fbc02d5c2c5e9ea90144a702` |

All four SHA-256s were recomputed on the M6 copy after the LAN rsync (24 Nov 20:3x PST) and match Codex's M4P values;
`HANDOFF.json` matches `STATUS.json` `handoff_sha256` (`95fb3580...`).
| `drafter_lut4_gptq/config.json` | 1,239 | `99775a3feac951a44abf8bdef0d4ceaf38e36a26508e1485d1875aa3f0ca3e26` |

- Held-out npz: SHA-256 receipt only (`f38cc018...`, regenerable on a VM); the 30 GB file was not downloaded.
- Target head SHA-256 `a8b0da8e...`, calibration `4f8d6aec...` (`metrics.json`).
- Copies: M4P `/Volumes/Models/forge-superadapter-jobB/forge-sa32-b-20261125T012642Z/` (kept), M6
  `/Volumes/SSD4TB/anemll-forge-research/adapters/super_adapter_drafter/forge-sa32-b-20261125T012642Z/`.

## Next

Core AI drafter build on the M6 (`coreai/dflash2_coreai_build.py`) from `drafter_lut4_gptq`, then the forge A/B
against the current drafter on the rank-32 adapter build.
