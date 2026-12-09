# Core AI Compile Cache & Cleanup Log (`qwen4-35B`)

**Hard Rule:** Every Core AI (`.aimodel`) compile or load test on **M6** or **iPhone (`iPhone-A20-Pro` / `iPhone-18-Pro-Max`)** MUST be logged below *before* running and purged *after* finishing so `aned`'s compile cache never accumulates orphaned entries.

## Connected Test Devices (`xcrun devicectl list devices`)
- **iPhone Duo (`iPhone-A20-Pro`):** `iPhone19,4` (A20 Pro), UDID `<REDACTED_IPHONE_UDID_1>` — `available (paired)`
- **iPhone 18 Pro Max (`iPhone-18-Pro-Max`):** `iPhone19,3` (A20 Pro), UDID `<REDACTED_IPHONE_UDID_2>` — `available (paired)`
- **Mac (`M6`):** `Mac18,5` (local host, `df -h /` must remain `>= 50 GiB` free before any Core AI compile)

## Cleanup Commands
- **iPhone (`CoreAIPhoneTest`):**
  - Per-model purge: `mode=purge` (`AIModelCache.default.deleteEntries(for: url)`)
  - Model + cache removal: `mode=remove rmdir=1`
  - Full app cache wipe: `mode=clearcache` (`AIModelCache.default.deleteAll()`)
- **Mac (`M6`):**
  - Journal every Core AI load via `deploy_journal` (`research/v8_prefill/v8/journal_compile.py`)
  - Delete test `.aimodel` cache entries via `AIModelCache.default.deleteEntries(for:)` / purge script immediately after each experiment.

## Test Entry Ledger

| Date | Device | Package / `main.hash` | Compile Mode | Size / `aned` Delta | Status | Cleaned At |
| --- | --- | --- | --- | ---: | --- | --- |
| 2026-12-08 17:43 | M6 (`Mac18,5`) | `qwen4_4L_lut4` (un-dedup) / `coreai-cache: 480cbcb7...` | `mode=2` | `263 MB` cache; `aned`: `251M` (`56FBC5D0.../1FAD8541...`) | `coreai-cache` & `/tmp` PURGED; `aned` dir logged for `sudo` purge | 2026-12-08 17:44 (`coreai-cache`) |
| 2026-12-08 17:44 | M6 (`Mac18,5`) | `qwen4_4L_lut4` (dedup 3-entry) / `coreai-cache: 401c08cf...` | `mode=2` | `87.8 MB` cache; `aned`: `170M` (`252C2F76.../D7378057...`) | `coreai-cache` & `/tmp` PURGED; `aned` dir logged for `sudo` purge | 2026-12-08 17:44 (`coreai-cache`) |
| 2026-12-08 17:45 | M6 (`Mac18,5`) | `qwen4_4L_lut2x16` (dedup 3-entry) / `coreai-cache: 49704e7d...` | `mode=2` | `44.0 MB` cache; `aned`: `77M` (`D8D2617D.../CE30FE1E...`) | `coreai-cache` & `/tmp` PURGED; `aned` dir logged for `sudo` purge | 2026-12-08 17:45 (`coreai-cache`) |
| 2026-12-08 18:41 | M6 (`Mac18,5`) | `qwen4_fullop_gdn_lut4` (full-op GDN, `fully_ane` verified!) / `coreai-cache: eae6003b...` | `mode=2` | `22.7 MB` pkg; `aned`: `22M` (`824F6F2E.../14DB6591...`) | `coreai-cache` & `/tmp` PURGED; `aned` dir logged for `sudo` purge | 2026-12-08 18:41 (`coreai-cache`) |
| 2026-12-08 19:19 | `iPhone-A20-Pro` (`iPhone19,4`, `h19p`) | `qwen4_gdn_fullop_1L` (`22.7 MB`) + `qwen4_dense_4L_proj` (`86.1 MB`, ANE+GPU+2x copies) via `Qwen4PhoneVerify -ane_probe` | on-device `h19p` ANE/GPU | `~220 MB` temp in `Documents/ane_probe/` + app `AIModelCache` | **100% PURGED:** `AIModelCache.default.deleteAll(): OK`, `Documents/ane_probe/` deleted, `/Volumes/SSD4TB/tmp/qwen4_ane_probe` deleted; **0 bytes on M6 `/`** | 2026-12-08 19:19 |
| 2026-12-08 19:57 | `iPhone-A20-Pro` (`iPhone19,4`, `h19p`) | `qwen4_real_blk0_fp16` (`91.8 MB`) + `qwen4_real_blk0_lut4` (`24.2 MB`) via `Qwen4PhoneVerify -real_blk0_ane` (2 runs) | on-device `h19p` ANE/GPU | `~116 MB` temp in `Documents/real_blk0/` + app `AIModelCache` | **100% PURGED:** `AIModelCache.default.deleteAll(): OK`, `Documents/real_blk0/` deleted, `/Volumes/SSD4TB/tmp/qwen4_real_blk0` & `qwen4_blk0_ref` deleted; **0 bytes on M6 `/`** | 2026-12-08 19:57 |
| 2026-12-08 20:04–20:18 | `iPhone-A20-Pro` (`iPhone19,4`, `h19p`) | `qwen4_gdn_only_blk0` (`FP16`, `QCONV_INT8`, `Had1024 LUT4/LUT6` `.aimodel` & offline-precompiled `h19p` `.aimodelc`, 5 runs via `-real_gdn_only_ane`) | on-device `h19p` + offline `xcrun coreai-build --platform iOS --architecture h19p` | `~220 MB` temp in `Documents/gdn_only_blk0/` + app `AIModelCache` | **100% PURGED:** `AIModelCache.default.deleteAll(): OK`, `Documents/gdn_only_blk0/` deleted (verified via `devicectl`: only 2 pinned GGUFs remain), `/Volumes/SSD4TB/tmp/qwen4_gdn_only_blk0` deleted; **0 bytes on M6 `/`** | 2026-12-08 20:18 |
| 2026-12-08 20:25 | `iPhone-A20-Pro` (`iPhone19,4`, `h19p`) | `qwen4_hybrid_blk0` (`blk0_gdn_int8.aimodelc` `34.6 MB` + `blk0_shexp_int8.aimodelc` `3.2 MB`, `4/4` & `3/3` `mps.fullyPlacedOnANE`) via `-hybrid_bench` | offline `xcrun coreai-build --platform iOS --architecture h19p` (zero on-device compile) | `37.8 MB` temp in `Documents/hybrid_blk0/` + app `AIModelCache` | **100% PURGED:** `AIModelCache.default.deleteAll(): OK`, `Documents/hybrid_blk0/` deleted (verified via `devicectl`: only 2 pinned GGUFs remain), `/Volumes/SSD4TB/tmp/qwen4_hybrid_blk0` deleted; **0 bytes on M6 `/`** | 2026-12-08 20:25 |
| 2026-12-08 20:31 | `iPhone-A20-Pro` (`iPhone19,4`, `h19p`) | `blk3_qsa_int8.aimodelc` (`30.6 MB`, `CTX=2048` QSA + indexer, `4/4 mps.fullyPlacedOnANE`) via `-qsa_blk3_ane` | offline `xcrun coreai-build --platform iOS --architecture h19p` (zero on-device compile) | `30.6 MB` temp in `Documents/qsa_blk3/` + app `AIModelCache` | **100% PURGED:** `AIModelCache.default.deleteAll(): OK`, `Documents/qsa_blk3/` deleted (verified via `devicectl`: only 2 pinned GGUFs remain), `/Volumes/SSD4TB/tmp/qwen4_qsa_blk3` deleted; **0 bytes on M6 `/`** | 2026-12-08 20:31 |
| 2026-12-08 20:56–21:01 | `iPhone-A20-Pro` (`iPhone19,4`, `h19p`) | `ane_h19p_chunks4/` (`chunk_00_09..chunk_30_39` `4×40/40 ANE` + `lm_head_int8` `2/2 ANE`, `1.96 GB` precompiled `.aimodelc` + `514 MB` `small_weights.bin`) via `-hybrid_full` & `HybridChatView` | offline `xcrun coreai-build --platform iOS --architecture h19p` (zero on-device compile cache entries!) | `2.47 GB` in `Documents/ane_h19p_chunks4/` (kept for live Demo Chat App; old 40-file `ane_h19p_int8` removed) | `AIModelCache.default.deleteAll(): OK` at CLI exit; `Documents/ane_h19p_int8` removed; **0 bytes on M6 `/`** | 2026-12-08 21:01 |
| 2026-12-08 21:12–21:26 | `iPhone-A20-Pro` (`iPhone19,4`, `h19p`) | Updated `chunk_30_39.aimodelc` (`394.1 MB`, `42/42 ANE` incl. Dec 7 refreshed `L40_t1` + `L40_sh_t1`) + `small_weights.bin` (`490 MB` incl. Dec 7 `blk.40.*`) in `Documents/ane_h19p_chunks4/` via `-hybrid_full -mtp 3` & `HybridChatView` | offline `xcrun coreai-build --platform iOS --architecture h19p` on `/Volumes/SSD4TB/` (zero on-device compile) | `2.50 GB` total in `Documents/ane_h19p_chunks4/` (active Demo Chat App; `AIModelCache` kept warm for `0.43s` boot — pass `-purge_cache` to wipe) | Active Demo Chat App deployed & verified (`0.43s` cached boot, `11.68–12.66 tok/s` MTP3, `thermal=nominal`); **0 bytes on M6 `/`** | active (purge via `-purge_cache`) |

### Exact Pending Root `aned` Cleanup Command (M6 — recovers `520 MB`)
```zsh
sudo rm -rf \
  /Library/Caches/com.apple.aned/26C5047e/ModelAssetsCache/-_unsigned/56FBC5D0F9C787FC8E9F8448AB5D6D634905781587AA2EBEBC520A1D42863F65/1FAD85414F7F4778EC7B2255931F84813B3BCC95CC5ADE22FC238AB727101806 \
  /Library/Caches/com.apple.aned/26C5047e/ModelAssetsCache/-_unsigned/252C2F76E0C84A76F33B2ABC1A03277DB836291440ADA2C6F0D4818A8A46030B/D7378057F96AF8F491A96356BAC052D666CAF80CC5488929CD07844F230B782C \
  /Library/Caches/com.apple.aned/26C5047e/ModelAssetsCache/-_unsigned/D8D2617DFF28A4D5575BD8378AC7E7F9166929A8079EE633A6079EE05758FBCC/CE30FE1EB9CAA3549C0B1ECE1B13769F28DFAE471F49585722868972AAF96666 \
  /Library/Caches/com.apple.aned/26C5047e/ModelAssetsCache/-_unsigned/824F6F2E2B7C3E7E1D2E046E0A28EF0CB3A5D4836180E28D96A633363401821A/14DB6591B9D8AAC5266DDCDFE2CE7C4445C76B673A54DE1FB91CCDA8A35DC146
```
*(Or run `sudo /Users/anemll/venvs/vq27b/bin/python scripts/ane_cache_cleanup.py --delete-orphans --recent 0` to purge all orphaned `-_unsigned` `aned` programs.)*
